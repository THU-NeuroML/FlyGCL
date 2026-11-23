import torch.utils.data as data
import os
import numpy as np
import glob

class FeatureRecord(object):
    def __init__(self, row):
        self._data = row

    @property
    def path1(self):
        # 对应 CVSV 的 Clip 1
        return self._data[0]

    @property
    def path2(self):
        # 对应 CVSV 的 Clip 2
        # 兼容处理：若文件里确实提供了配对的第二路径则读取，否则默认相同（防越界）
        if len(self._data) > 1:
            return self._data[1]
        return self._data[0]

class SkillDataSet(data.Dataset):
    def __init__(self, root_path, list_file, ftr_tmpl='{}_{}.npz', action_select='06,13,14,15,18,20', use_exo=False, exo_root_path=None, num_clip=16):

        self.root_path = root_path
        self.list_file = list_file
        self.ftr_tmpl = ftr_tmpl
        self.action_select = action_select

        self.use_exo = use_exo
        self.exo_root_path = exo_root_path

        # CVSV 核心对齐：官方序列匹配的默认片段长度为 16
        self.num_clip = num_clip

        self._parse_list()

    def _sample_frames(self, features, target_len=16):
        """均匀采样将变长特征对齐到统一帧数"""
        t = features.shape[0]
        if t == target_len:
            return features
        # 均匀生成 target_len 个索引
        indices = np.linspace(0, t - 1, target_len, dtype=int)
        return features[indices]

    def _load_features(self, vid):
        addr = vid if os.path.isabs(vid) else os.path.join(self.root_path, vid + ".npz")
        features = np.load(addr)['arr_0'][0].astype(np.float32)
        # 统一采样到 num_clip 帧 (CVSV 默认为 16)
        features = self._sample_frames(features, target_len=self.num_clip)
        return features # [num_clip, 512]

    def _parse_list(self):
        self.pair_list = [FeatureRecord(x.strip().split(' ')) for x in open(self.list_file)]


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
        new_targets = []
        for idx, pair in enumerate(self.pair_list):
            action_str = pair._data[0].split('_')[0]
            if action_str in this_action_select:
                new_pair_list.append(pair)
                new_targets.append(self.targets[idx])

        self.pair_list = new_pair_list
        self.targets = new_targets
        print('action choices:', this_action_select, 'len:', len(self.pair_list))

    def __getitem__(self, index):
        record = self.pair_list[index]
        target = self.targets[index]
        return self.get(record, target)

    def get(self, record, target):
        vid1 = self._load_features(record.path1)
        vid2 = self._load_features(record.path2)


        # CVSV 核心特征提取：获取视频视角的标签 (Ego 还是 Exo)
        # 用于后续严格对齐 Github 中 `intra_view_auc` 和 `inter_view_auc` 的评测

        is_ego1 = 'exo' not in record.path1.lower()
        is_ego2 = 'exo' not in record.path2.lower()
        action_name = record.path1.split('_')[0]


        if self.use_exo:
            this_action = action_name
            # --- 智能搜寻 Exo 数据的逻辑 (兼容性保留) ---
            search_dirs = []
            if self.exo_root_path and os.path.exists(self.exo_root_path):
                search_dirs.append(self.exo_root_path)
            if self.root_path and os.path.exists(self.root_path) and self.root_path not in search_dirs:
                search_dirs.append(self.root_path)

            exo_paths = []
            for sdir in search_dirs:
                exo_paths.extend(glob.glob(os.path.join(sdir, f"*{this_action}*exo*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, f"*{this_action}*Exo*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, this_action, "*exo*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, this_action, "*Exo*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, "exo", f"*{this_action}*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, "Exo", f"*{this_action}*.npz")))

            exo_paths = list(set(exo_paths)) # 去重

            if len(exo_paths) == 0:
                raise FileNotFoundError(
                    f"\n[Ego-Exo Data Error] 找不到动作 '{this_action}' 的 Exo 数据！"
                )

            exo_paths.sort()
            exo_path = np.random.choice(exo_paths)
            vid_exo = self._load_features(os.path.abspath(exo_path))

            return vid1, vid2, vid_exo, target, is_ego1, is_ego2, action_name

        # 默认无用 Exo 特征的三元组时的标准返回
        return vid1, vid2, target, is_ego1, is_ego2, action_name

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
