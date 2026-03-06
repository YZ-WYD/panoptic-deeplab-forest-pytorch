class Path(object):
    @staticmethod
    def db_root_dir(dataset):
        if dataset == 'pascal':
            # folder that contains VOCdevkit/.
            return '/home/tjosh/datasets/VOCdevkit/VOC2012/'
        elif dataset == 'sbd':
            # folder that contains dataset/.
            return '/home/tjosh/datasets/semseg_benchmark/benchmark_RELEASE/'
        elif dataset == 'cityscapes':
            # foler that contains leftImg8bit/
            return '/home/tjosh/datasets/cityscapes/leftImg8bit_trainvaltest/'
        elif dataset == 'coco':
            return '/media/tjosh/vault/dataset/panoptic_segmentation/'
        elif dataset == 'forest':  # <--- 添加这里
            # 返回你的 datasets 文件夹所在的绝对路径或相对路径
            return 'datasets/forest_nanning/'
        else:
            print('Dataset {} not available.'.format(dataset))
            raise NotImplementedError
