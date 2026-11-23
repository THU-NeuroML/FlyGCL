import torch.utils.data as data
import os
import numpy as np
import glob

class FeatureRecord(object):
    def __init__(self, row):
        self._data = row

    @property
    def path_better(self):
        return self._data[0]

    @property
    def path_worse(self):
        return self._data[1]

class SkillDataSet(data.Dataset):
    def __init__(self, root_path, list_file, ftr_tmpl='{}_{}.npz', action_select='06,13,14,15,18,20', use_exo=False, exo_root_path=None):

        self.root_path = root_path
        self.list_file = list_file
        self.ftr_tmpl = ftr_tmpl
        self.action_select = action_select

        self.use_exo = use_exo
        self.exo_root_path = exo_root_path

        self._parse_list()

    def _sample_frames(self, features, target_len=400):
        """均匀采样将变长特征对齐到统一帧数"""
        t = features.shape[0]
        if t == target_len:
            return features
        # 均匀生成 target_len 个索引
        indices = np.linspace(0, t - 1, target_len, dtype=int)
        return features[indices]

    def _load_features(self, vid):
        addr = os.path.join(self.root_path, vid+'.npz')
        features = np.load(addr)['arr_0'][0].astype(np.float32)
        # 统一采样到 10 帧 (匹配 RAAN num_samples)
        features = self._sample_frames(features, target_len=10)
        return features # 10, 512

    def _load_features_exo(self, addr):
        features = np.load(addr)['arr_0'][0].astype(np.float32)
        # 统一采样到 10 帧
        features = self._sample_frames(features, target_len=10)
        return features # 10, 512

    def _parse_list(self):
        self.pair_list = [FeatureRecord(x.strip().split(' ')) for x in open(self.list_file)]

        # --- 为 OnlineSampler 准备全局类名和标签 ---
        self.classes = sorted(list(set([pair._data[0].split('_')[0] for pair in self.pair_list])))
        self.targets = [self.classes.index(pair._data[0].split('_')[0]) for pair in self.pair_list]

        if self.action_select == '':
            print('please select action')
            exit()

        # --- 支持 'all' 参数，允许加载所有类别 ---
        if self.action_select == 'all':
            this_action_select = self.classes
        elif ',' not in self.action_select:
            this_action_select = [self.action_select.strip()]
        else:
            this_action_select = [x.strip() for x in self.action_select.split(',')]

        new_pair_list = []
        for pair in self.pair_list:
            action_str = pair._data[0].split('_')[0]
            if action_str in this_action_select:
                new_pair_list.append(pair)

        self.pair_list = new_pair_list
        print('action choices:', this_action_select, 'len:', len(self.pair_list))

    def __getitem__(self, index):
        record = self.pair_list[index]
        return self.get(record,index)

    def get(self, record, index):
        vid1 = self._load_features(record.path_better)
        vid2 = self._load_features(record.path_worse)

        if self.use_exo:
            this_action = record.path_better.split('_')[0]


            search_dirs = []
            if self.exo_root_path and os.path.exists(self.exo_root_path):
                search_dirs.append(self.exo_root_path)
            # 如果没提供 exo_root_path，就在存放主特征的 root_path 里找
            if self.root_path and os.path.exists(self.root_path) and self.root_path not in search_dirs:
                search_dirs.append(self.root_path)

            exo_paths = []
            for sdir in search_dirs:
                # 策略 1: 文件名中同时包含 "动作名" 和 "exo" (例如: Pushups_exo_01.npz)
                exo_paths.extend(glob.glob(os.path.join(sdir, f"*{this_action}*exo*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, f"*{this_action}*Exo*.npz")))
                # 策略 2: 在以动作命名的子文件夹下 (例如: Pushups/*exo*.npz)
                exo_paths.extend(glob.glob(os.path.join(sdir, this_action, "*exo*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, this_action, "*Exo*.npz")))
                # 策略 3: 在专门的 exo 子文件夹下 (例如: exo/Pushups_01.npz)
                exo_paths.extend(glob.glob(os.path.join(sdir, "exo", f"*{this_action}*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, "Exo", f"*{this_action}*.npz")))

            exo_paths = list(set(exo_paths)) # 去重

            if len(exo_paths) == 0:
                raise FileNotFoundError(
                    f"\n[Ego-Exo Data Error] 找不到动作 '{this_action}' 的 Exo 数据！\n"
                    f"代码正在这些文件夹下寻找: {search_dirs}\n"
                    f"请确保你的 Exo 特征文件名中带有 'exo' 字样，例如: '{this_action}_exo_001.npz'"
                )

            exo_paths.sort()
            # 随机选取一个该动作的 Exo 标准视频特征作为参照
            exo_path = np.random.choice(exo_paths)
            vid_exo = self._load_features_exo(exo_path)
            return vid1, vid2, vid_exo
        else:
            return vid1, vid2

    def __len__(self):
        return len(self.pair_list)


class FeatureRecordSingle(object):
    def __init__(self, row):
        self._data = row

    @property
    def path(self):
        return self._data[0]

class SkillDataSetSingle(SkillDataSet):
    def _parse_list(self):
        self.pair_list = [FeatureRecordSingle(x.strip().split(' ')) for x in open(self.list_file)]

    def get(self, record):
        vid = self._load_features(record.path)
        name = record.path.split('/')[-1]
        return name, vid
