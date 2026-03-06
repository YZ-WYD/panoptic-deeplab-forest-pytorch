import glob
import os
import shutil
from collections import OrderedDict

import torch


class Saver(object):

    def __init__(self, args):
        self.args = args

        # ============================================================
        # 🆕 [新增] 优先检查是否有用户强制指定的 save_dir
        # ============================================================
        if hasattr(args, 'save_dir') and args.save_dir is not None:
            # 如果指定了 save-dir，我们就直接用它
            self.experiment_dir = args.save_dir
            self.directory = args.save_dir  # 让 directory 也指向这里，防止 model_best 跑偏
            self.runs = []  # 自定义模式下，不进行跨实验比较

            if not os.path.exists(self.experiment_dir):
                os.makedirs(self.experiment_dir)
            print(f"🔥 [Saver] Using custom save directory: {self.experiment_dir}")

        else:
            # ============================================================
            # [原有逻辑] 自动生成 experiment_id 目录
            # ============================================================
            self.directory = os.path.join('run', args.dataset, args.checkname)
            self.runs = sorted(
                glob.glob(os.path.join(self.directory, 'experiment_*')))
            run_id = int(self.runs[-1].split('_')[-1]) + 1 if self.runs else 0

            self.experiment_dir = os.path.join(
                self.directory, 'experiment_{}'.format(str(run_id)))
            if not os.path.exists(self.experiment_dir):
                os.makedirs(self.experiment_dir)

    def save_checkpoint(self, state, is_best, filename='checkpoint.pth.tar'):
        """Saves checkpoint to disk"""
        # 保存常规 checkpoint 到 experiment_dir (或者自定义目录)
        filepath = os.path.join(self.experiment_dir, filename)
        torch.save(state, filepath)

        # 保存 best_pred.txt
        if is_best:
            best_pred = state['best_pred']
            with open(os.path.join(self.experiment_dir, 'best_pred.txt'), 'w') as f:
                f.write(str(best_pred))

            # ============================================================
            # [修改] model_best 的保存逻辑
            # ============================================================
            # 如果有历史 runs (自动模式)，则比较历史最佳
            if self.runs:
                previous_miou = [0.0]
                for run in self.runs:
                    run_id = run.split('_')[-1]
                    path = os.path.join(self.directory, 'experiment_{}'.format(
                        str(run_id)), 'best_pred.txt')
                    if os.path.exists(path):
                        with open(path, 'r') as f:
                            miou = float(f.readline())
                            previous_miou.append(miou)
                    else:
                        continue
                max_miou = max(previous_miou)

                # 如果当前比历史所有实验都好，保存 model_best
                # 注意：这里我们依然保存在 directory (父目录)，这是为了保持原有逻辑的兼容性
                # 但如果你用了 save-dir，self.directory 就是 self.experiment_dir，所以它就在里面！
                if best_pred > max_miou:
                    shutil.copyfile(filepath, os.path.join(
                        self.directory, 'model_best.pth.tar'))
            else:
                # 如果没有历史 runs (或者自定义模式 runs=[])
                # 直接保存 model_best 到当前目录
                shutil.copyfile(filepath, os.path.join(
                    self.experiment_dir, 'model_best.pth.tar'))

    def save_experiment_config(self):
        logfile = os.path.join(self.experiment_dir, 'parameters.txt')
        log_file = open(logfile, 'w')
        p = OrderedDict()
        p['dataset'] = self.args.dataset  # 修正了原代码拼写错误 'datset' -> 'dataset'
        p['backbone'] = self.args.backbone
        p['out_stride'] = self.args.out_stride
        p['lr'] = self.args.lr
        p['lr_scheduler'] = self.args.lr_scheduler
        p['loss_type'] = self.args.loss_type
        p['epoch'] = self.args.epochs
        p['base_size'] = self.args.base_size
        p['crop_size'] = self.args.crop_size

        # 记录 save_dir 如果存在
        if hasattr(self.args, 'save_dir') and self.args.save_dir:
            p['save_dir'] = self.args.save_dir

        for key, val in p.items():
            log_file.write(key + ':' + str(val) + '\n')
        log_file.close()