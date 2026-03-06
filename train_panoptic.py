import argparse
import os
import numpy as np
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from dataloaders import make_data_loader
from modeling.panoptic_deeplab import PanopticDeepLab
from modeling.sync_batchnorm.replicate import patch_replication_callback
from mypath import Path
from utils.calculate_weights import calculate_weigths_labels
from utils.loss import PanopticLosses
from utils.metrics import Evaluator
from utils.saver import Saver
from utils.summaries import TensorboardSummary

torch.cuda.empty_cache()


class Trainer(object):
    def __init__(self, args):
        self.args = args
        self.saver = Saver(args)
        self.saver.save_experiment_config()
        self.summary = TensorboardSummary(self.saver.experiment_dir)
        self.writer = self.summary.create_summary()

        kwargs = {"num_workers": args.workers, "pin_memory": True}
        (self.train_loader, self.val_loader, self.test_loader, self.nclass) = make_data_loader(args, **kwargs)

        model = PanopticDeepLab(
            num_classes=self.nclass,
            backbone=args.backbone,
            output_stride=args.out_stride,
            sync_bn=args.sync_bn,
            freeze_bn=args.freeze_bn,
            in_channels=args.in_channels,
        )

        if args.create_params:
            train_params = [
                {"params": model.get_1x_lr_params(), "lr": args.lr},
                {"params": model.get_10x_lr_params(), "lr": args.lr * 10},
            ]
        else:
            train_params = model.parameters()

        optimizer = torch.optim.SGD(
            train_params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov
        )

        if args.use_balanced_weights:
            classes_weights_path = os.path.join(Path.db_root_dir(args.dataset), args.dataset + "_classes_weights.npy")
            if os.path.isfile(classes_weights_path):
                weight = np.load(classes_weights_path)
            else:
                weight = calculate_weigths_labels(args.dataset, self.train_loader, self.nclass)
            weight = torch.from_numpy(weight.astype(np.float32))
        else:
            weight = None
        self.criterion = PanopticLosses(weight=weight, cuda=args.cuda).build_loss(mode=args.loss_type)

        self.model, self.optimizer = model, optimizer
        self.evaluator = Evaluator(self.nclass)
        self.scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.89, patience=2, verbose=True)

        if args.cuda:
            self.model = torch.nn.DataParallel(self.model, device_ids=self.args.gpu_ids)
            patch_replication_callback(self.model)
            self.model = self.model.cuda()

        self.best_pred = 0.0
        if args.resume is not None:
            if not os.path.isfile(args.resume):
                raise RuntimeError("=> no checkpoint found at '{}'".format(args.resume))
            checkpoint = torch.load(args.resume)
            args.start_epoch = checkpoint["epoch"]
            if args.cuda:
                self.model.module.load_state_dict(checkpoint["state_dict"])
            else:
                self.model.load_state_dict(checkpoint["state_dict"])
            if not args.ft:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.best_pred = checkpoint["best_pred"]
            print("=> loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint["epoch"]))

        if args.ft:
            args.start_epoch = 0

    def training(self, epoch):
        train_loss = 0.0
        semantic_loss_out = 0.0
        center_loss_out = 0.0
        reg_x_loss_out = 0.0
        reg_y_loss_out = 0.0
        self.model.train()
        tbar = tqdm(self.train_loader)
        num_img_tr = len(self.train_loader)
        for i, sample in enumerate(tbar):
            # 原版只取这5个，没有 edge
            image, label, center, x_reg, y_reg = sample["image"], sample["label"], sample["center"], sample["x_reg"], \
            sample["y_reg"]
            if self.args.cuda:
                image, label, center, x_reg, y_reg = image.cuda(), label.cuda(), center.cuda(), x_reg.cuda(), y_reg.cuda()
            self.optimizer.zero_grad()

            # 原版只返回4个
            output = self.model(image)

            # 原版Loss
            (semantic_loss, center_loss, reg_x_loss, reg_y_loss) = self.criterion.forward(output, label, center, x_reg,
                                                                                          y_reg)
            loss = semantic_loss + center_loss + reg_x_loss + reg_y_loss
            loss.backward()
            self.optimizer.step()

            train_loss += loss.item()
            semantic_loss_out += semantic_loss.item()
            center_loss_out += center_loss.item()
            reg_x_loss_out += reg_x_loss.item()
            reg_y_loss_out += reg_y_loss.item()
            tbar.set_description(
                "Loss: %.3f, Sem: %.3f, Cen: %.3f, Reg: %.3f" % (
                train_loss / (i + 1), semantic_loss_out / (i + 1), center_loss_out / (i + 1),
                (reg_x_loss_out + reg_y_loss_out) / (i + 1))
            )

            self.writer.add_scalar("train/semantic_loss_iter", semantic_loss.item(), i + num_img_tr * epoch)
            self.writer.add_scalar("train/center_loss_iter", center_loss.item(), i + num_img_tr * epoch)
            self.writer.add_scalar("train/total_loss_iter", loss.item(), i + num_img_tr * epoch)

        self.writer.add_scalar("train/total_loss_epoch", train_loss, epoch)
        print("[Epoch: %d, numImages: %5d]" % (epoch, i * self.args.batch_size + image.data.shape[0]))
        print("Loss: %.3f" % train_loss)

        if self.args.no_val:
            self.saver.save_checkpoint({
                "epoch": epoch + 1,
                "state_dict": self.model.module.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "best_pred": self.best_pred,
            }, is_best=False)

    def validation(self, epoch):
        self.model.eval()
        self.evaluator.reset()
        tbar = tqdm(self.val_loader, desc="\r")
        test_loss = 0.0
        for i, sample in enumerate(tbar):
            image, label, center, x_reg, y_reg = sample["image"], sample["label"], sample["center"], sample["x_reg"], \
            sample["y_reg"]
            if self.args.cuda:
                image, label, center, x_reg, y_reg = image.cuda(), label.cuda(), center.cuda(), x_reg.cuda(), y_reg.cuda()
            with torch.no_grad():
                output = self.model(image)
            (semantic_loss, center_loss, reg_x_loss, reg_y_loss) = self.criterion.forward(output, label, center, x_reg,
                                                                                          y_reg)
            loss = semantic_loss + center_loss + reg_x_loss + reg_y_loss
            test_loss += loss.item()
            tbar.set_description("Test loss: %.3f" % (test_loss / (i + 1)))
            pred = output[0].data.cpu().numpy()
            label = label.cpu().numpy()
            pred = np.argmax(pred, axis=1)
            self.evaluator.add_batch(label, pred)

        Acc = self.evaluator.Pixel_Accuracy()
        Acc_class = self.evaluator.Pixel_Accuracy_Class()
        mIoU = self.evaluator.Mean_Intersection_over_Union()
        FWIoU = self.evaluator.Frequency_Weighted_Intersection_over_Union()
        self.writer.add_scalar("val/total_loss_epoch", test_loss, epoch)
        self.writer.add_scalar("val/mIoU", mIoU, epoch)
        print("Validation:")
        print("Acc:{}, Acc_class:{}, mIoU:{}, fwIoU: {}".format(Acc, Acc_class, mIoU, FWIoU))
        print("Loss: %.3f" % test_loss)

        new_pred = mIoU
        if new_pred > self.best_pred:
            is_best = True
            self.best_pred = new_pred
            self.saver.save_checkpoint({
                "epoch": epoch + 1,
                "state_dict": self.model.module.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "best_pred": self.best_pred,
            }, is_best)


def main():
    parser = argparse.ArgumentParser(description="PyTorch Panoptic Deeplab Training")
    parser.add_argument('--in-channels', type=int, default=4, help='input channels')
    parser.add_argument("--backbone", type=str, default="resnet_3stage",
                        choices=["xception_3stage", "mobilenet_3stage", "resnet_3stage"], help="backbone name")
    parser.add_argument("--out-stride", type=int, default=16, help="network output stride")
    parser.add_argument("--dataset", type=str, default="forest", choices=["pascal", "coco", "cityscapes", "forest"],
                        help="dataset name")
    parser.add_argument("--task", type=str, default="panoptic", choices=["segmentation", "panoptic"],
                        help="training task")
    parser.add_argument("--use-sbd", action="store_true", default=True, help="whether to use SBD dataset")
    parser.add_argument("--workers", type=int, default=0, metavar="N", help="dataloader threads")
    parser.add_argument("--base-size", type=int, default=512, help="base image size")
    parser.add_argument("--crop-size", type=int, default=512, help="crop image size")
    parser.add_argument("--sync-bn", type=bool, default=None, help="whether to use sync bn")
    parser.add_argument("--freeze-bn", type=bool, default=False, help="whether to freeze bn parameters")
    parser.add_argument("--loss-type", type=str, default="ce", choices=["ce", "focal"], help="loss func type")
    parser.add_argument("--epochs", type=int, default=100, metavar="N", help="number of epochs to train")
    parser.add_argument("--start_epoch", type=int, default=0, metavar="N", help="start epochs")
    parser.add_argument("--batch-size", type=int, default=2, metavar="N", help="input batch size")
    parser.add_argument("--test-batch-size", type=int, default=None, metavar="N", help="input batch size")
    parser.add_argument("--use-balanced-weights", action="store_true", default=False,
                        help="whether to use balanced weights")
    parser.add_argument("--lr", type=float, default=0.001, metavar="LR", help="learning rate")
    parser.add_argument("--lr-scheduler", type=str, default="poly", choices=["poly", "step", "cos"],
                        help="lr scheduler mode")
    parser.add_argument("--momentum", type=float, default=0.9, metavar="M", help="momentum")
    parser.add_argument("--weight-decay", type=float, default=5e-4, metavar="M", help="w-decay")
    parser.add_argument("--nesterov", action="store_true", default=False, help="whether use nesterov")
    parser.add_argument("--no-cuda", action="store_true", default=False, help="disables CUDA training")
    parser.add_argument("--gpu-ids", type=str, default="0", help="use which gpu to train")
    parser.add_argument("--seed", type=int, default=1, metavar="S", help="random seed")
    parser.add_argument("--resume", type=str, default=None, help="put the path to resuming file if needed")
    parser.add_argument("--checkname", type=str, default=None, help="set the checkpoint name")
    parser.add_argument("--ft", action="store_true", default=False, help="finetuning on a different dataset")
    parser.add_argument("--eval-interval", type=int, default=1, help="evaluation interval")
    parser.add_argument("--no-val", action="store_true", default=False, help="skip validation during training")
    parser.add_argument("--create-params", action="store_true", default=False,
                        help="create manual parameter groups for optimizer")
    # 🆕 原版这里没有 save-dir
    parser.add_argument("--save-dir", type=str, default="workdir", help="Direct path to save checkpoints")

    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    if args.cuda:
        try:
            args.gpu_ids = [int(s) for s in args.gpu_ids.split(",")]
        except ValueError:
            raise ValueError("Argument --gpu_ids must be a comma-separated list of integers only")

    if args.sync_bn is None:
        if args.cuda and len(args.gpu_ids) > 1:
            args.sync_bn = True
        else:
            args.sync_bn = False

    if args.batch_size is None:
        args.batch_size = 4 * len(args.gpu_ids)

    if args.test_batch_size is None:
        args.test_batch_size = args.batch_size

    if args.checkname is None:
        args.checkname = "panoptic-deeplab-" + str(args.backbone)
    print(args)
    torch.manual_seed(args.seed)
    trainer = Trainer(args)
    print("Starting Epoch:", trainer.args.start_epoch)
    print("Total Epoches:", trainer.args.epochs)
    for epoch in range(trainer.args.start_epoch, trainer.args.epochs):
        trainer.training(epoch)
        if not trainer.args.no_val and epoch % args.eval_interval == (args.eval_interval - 1):
            trainer.validation(epoch)
            trainer.scheduler.step(trainer.best_pred)
            print('\n=>Epoches %i, previous best = %.4f' % (epoch, trainer.best_pred))

    trainer.writer.close()


if __name__ == "__main__":
    main()