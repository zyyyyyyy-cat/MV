import glob
import os.path as osp
import re

from .bases import BaseImageDataset


class WHU_MARS(BaseImageDataset):
    """WHU-MARS (Zhao et al., CVPR 2026), https://github.com/msm8976/WHU-MARS

    Expected layout: <root>/<subdir>/{train,query,test}/{RGB,IR,Thermal}/*.jpg,
    with file names '{pid}_c{camera}_m{modality}_f{frame}.jpg'. Cameras c1-c5
    are ground cameras and c6-c7 are aerial.

    protocol 'ALL' is the AS-ReID protocol. protocol 'GD' (WHU-MARS-1000-GD)
    keeps ground (c1-c5) daytime (identity ids 1000-1999) query and gallery
    images; the training set is never filtered, so the model trained under
    'ALL' is evaluated directly.
    """
    GD_PID_RANGE = (1000, 2000)
    GD_MAX_GROUND_CAM = 5

    def __init__(self, root='', subdir='WHU-MARS', modalities=None, protocol='ALL', verbose=True):
        super(WHU_MARS, self).__init__()
        if modalities is None:
            raise ValueError('DATASETS.MODALITIES is not set')
        self.modality_ls = list(modalities)
        self.protocol = str(protocol).upper()
        if self.protocol not in ('ALL', 'GD'):
            raise ValueError("DATASETS.PROTOCOL must be 'ALL' or 'GD', got {!r}".format(protocol))
        self.dataset_dir = osp.join(root, subdir)
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'test')

        self._check_before_run()
        gd = self.protocol == 'GD'
        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False, gd=gd)
        gallery = self._process_dir(self.gallery_dir, relabel=False, gd=gd)
        if not any(len(v) for v in query.values()):
            raise RuntimeError('no query images found in {}'.format(self.query_dir))

        if verbose:
            print('=> WHU-MARS loaded (split: {}, protocol: {})'.format(subdir, self.protocol))
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery
        self.num_train_pids, self.num_train_imgs, self.num_train_cams, _ = self.get_imagedata_info(self.train)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        for d in (self.dataset_dir, self.train_dir, self.query_dir, self.gallery_dir):
            if not osp.exists(d):
                raise RuntimeError("'{}' is not available".format(d))
        for d in (self.train_dir, self.query_dir, self.gallery_dir):
            for m in self.modality_ls:
                if not osp.isdir(osp.join(d, m)):
                    raise RuntimeError("'{}' is not available".format(osp.join(d, m)))

    def _keep(self, pid, camid, gd):
        """camid is one-based here, as in the file name."""
        if not gd:
            return True
        lo, hi = self.GD_PID_RANGE
        return lo <= pid < hi and camid <= self.GD_MAX_GROUND_CAM

    def _process_dir(self, dir_path, relabel=False, gd=False):
        dataset = dict()
        pid_container = set()
        pattern = re.compile(r'(\d+)_c(\d+)')

        for modality_name in self.modality_ls:
            img_paths = sorted(glob.glob(osp.join(dir_path, modality_name, '*.jpg')))
            for img_path in img_paths:
                pid, camid = map(int, pattern.search(osp.basename(img_path)).groups())
                if not self._keep(pid, camid, gd):
                    continue
                pid_container.add(pid)

        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        for mindex, modality_name in enumerate(self.modality_ls, 1):
            img_paths = sorted(glob.glob(osp.join(dir_path, modality_name, '*.jpg')))
            for img_path in img_paths:
                pid, camid = map(int, pattern.search(osp.basename(img_path)).groups())
                if not self._keep(pid, camid, gd):
                    continue
                camid -= 1  # zero-based
                if relabel:
                    pid = pid2label[pid]
                dataset.setdefault(modality_name, []).append((img_path, pid, camid, mindex))
        return dataset
