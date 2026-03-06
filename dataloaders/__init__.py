from dataloaders.datasets import cityscapes, coco, combine_dbs, pascal, sbd, forest, forest_edge
from torch.utils.data import DataLoader


def make_data_loader(args, **kwargs):

    if args.dataset == "pascal":
        if args.task == "segmentation":
            train_set = pascal.VOCSegmentation(args, split="train")
            val_set = pascal.VOCSegmentation(args, split="val")
            if args.use_sbd:
                sbd_train = sbd.SBDSegmentation(args, split=["train", "val"])
                train_set = combine_dbs.CombineDBs(
                    [train_set, sbd_train], excluded=[val_set]
                )
        elif args.task == "panoptic":
            train_set = pascal.VOCPanoptic(args, split="train")
            val_set = pascal.VOCPanoptic(args, split="val")

        num_class = train_set.NUM_CLASSES
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, **kwargs
        )
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False, **kwargs
        )

        test_loader = None
        return train_loader, val_loader, test_loader, num_class

    elif args.dataset == "cityscapes":
        if args.task == "segmentation":
            train_set = cityscapes.CityscapesSegmentation(args, split="train")
            val_set = cityscapes.CityscapesSegmentation(args, split="val")
            test_set = cityscapes.CityscapesSegmentation(args, split="test")
        elif args.task == "panoptic":
            train_set = cityscapes.CityscapesPanoptic(args, split="train")
            val_set = cityscapes.CityscapesPanoptic(args, split="val")
            test_set = cityscapes.CityscapesPanoptic(args, split="test")
        else:
            print("UNKNOWN TASK!")
            raise
        num_class = train_set.NUM_CLASSES
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, **kwargs
        )
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False, **kwargs
        )
        test_loader = DataLoader(
            test_set, batch_size=args.batch_size, shuffle=False, **kwargs
        )

        return train_loader, val_loader, test_loader, num_class

    elif args.dataset == "coco":
        train_set = coco.COCOSegmentation(args, split="train")
        val_set = coco.COCOSegmentation(args, split="val")
        num_class = train_set.NUM_CLASSES
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, **kwargs
        )
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False, **kwargs
        )
        test_loader = None
        return train_loader, val_loader, test_loader, num_class

    elif args.dataset == 'forest':  # <--- 添加这个判断块
        # 这里的 num_classes=7 是根据你的 7 个类别设定的
        train_set = forest.ForestPanoptic(args, split='train')
        val_set = forest.ForestPanoptic(args, split='val')

        num_class = train_set.NUM_CLASSES
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,drop_last=True, **kwargs)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,drop_last=True, **kwargs)
        test_loader = None

        return train_loader, val_loader, test_loader, num_class
        # =========================================================
        # 🆕 [修改2] 新增 forest_edge 分支
        # =========================================================
    elif args.dataset == 'forest_edge':
        # 这里调用的是 ForestEdgeDataset (我们刚写好的那个类)
        train_set = forest_edge.ForestEdgeDataset(args, split='train')
        val_set = forest_edge.ForestEdgeDataset(args, split='val')

        num_class = train_set.NUM_CLASSES

        # DataLoader 配置和上面一样
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, **kwargs)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=True, **kwargs)
        test_loader = None

        return train_loader, val_loader, test_loader, num_class

    else:
        raise NotImplementedError

