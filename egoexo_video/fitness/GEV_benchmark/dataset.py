import torch.utils.data as data
import os
import numpy as np
import glob
import torch

class FeatureRecord(object):
    def __init__(self, row):
        self._data = row

    @property
    def path1(self):
        # 对应 CVSV 的 Clip 1 / GEV 的主要视频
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

        # 序列匹配的默认片段长度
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
        # 如果文件不存在，进行保护性提示
        if not os.path.exists(addr):
            raise FileNotFoundError(f"[Dataset Error] Cannot find video feature: {addr}")
        features = np.load(addr)['arr_0'][0].astype(np.float32)
        # 统一采样到 num_clip 帧
        features = self._sample_frames(features, target_len=self.num_clip)
        return features # [num_clip, Dim]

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

        is_ego1 = 'exo' not in record.path1.lower()
        is_ego2 = 'exo' not in record.path2.lower()
        action_name = record.path1.split('_')[0]

        if self.use_exo:
            this_action = action_name
            # --- 智能搜寻 Exo 数据的逻辑 ---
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

        # 默认返回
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


def _load_guidance_arrays(path):
    """Read text embeddings or judgement vectors indexed by their file stem."""
    if os.path.isdir(path):
        return {
            os.path.splitext(os.path.basename(file))[0]: np.load(file, allow_pickle=False)
            for file in glob.glob(os.path.join(path, "*.npy"))
        }
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


class GEVDataSet(SkillDataSet):
    """Video features, text guidance, and binary execution judgements."""

    def __init__(self, root_path, text_feat_path, gev_label_path, max_text_len=10, **kwargs):
        self.text_features = _load_guidance_arrays(text_feat_path)
        self.labels = _load_guidance_arrays(gev_label_path)
        self.labels_by_record = {}
        for key in self.labels:
            record_id = key.split("_action_")[0]
            self.labels_by_record.setdefault(record_id, key)
        self.max_text_len = max_text_len
        super().__init__(root_path, **kwargs)

    def _load_text_features(self, action_name):
        if action_name not in self.text_features:
            raise KeyError(f"No text guidance for action {action_name!r}")
        return self.text_features[action_name].astype(np.float32, copy=False)

    def _load_gev_labels(self, vid_name):
        parts = vid_name.split("_")
        record_id = parts[2] if len(parts) >= 3 else None
        key = self.labels_by_record.get(record_id, vid_name)
        if key not in self.labels:
            raise KeyError(f"No execution judgement for clip {vid_name!r}")
        return self.labels[key].astype(np.float32, copy=False)

    def _pad_sequence(self, sequence, max_len):
        """将序列 pad 到最大长度，并生成 mask (True 表示无效 Padding 区域)"""
        seq_len = sequence.shape[0]
        feat_dim = sequence.shape[1]

        padded_seq = np.zeros((max_len, feat_dim), dtype=np.float32)
        mask = np.ones((max_len,), dtype=bool) # 默认全是 True (Padding)

        actual_len = min(seq_len, max_len)
        padded_seq[:actual_len] = sequence[:actual_len]
        mask[:actual_len] = False # 有效区域为 False

        return padded_seq, mask, actual_len

    def get(self, record, target):
        # 1. 加载视频特征 (默认通过 sample_frames 对齐到 self.num_clip，故无需额外 pad 视频)
        # 注意：此处只用 path1 作为主要待验证视频
        vid_feat = self._load_features(record.path1)
        v_len = self.num_clip
        vid_mask = np.zeros((self.num_clip,), dtype=bool) # 对于固定帧数，mask全是 False(有效)

        action_name = record.path1.split('_')[0]

        # 2. 加载语言特征与标签，并进行 Padding
        raw_lan_feat = self._load_text_features(action_name)
        lan_feat, lan_mask, l_len = self._pad_sequence(raw_lan_feat, self.max_text_len)

        raw_labels = self._load_gev_labels(record.path1)
        # 标签也需要 Pad 到一致的长度，为了不影响 loss 计算，无效位置补 0 即可
        padded_labels = np.zeros((self.max_text_len,), dtype=np.float32)
        actual_l = min(len(raw_labels), self.max_text_len)
        padded_labels[:actual_l] = raw_labels[:actual_l]

        # 3. 兼容双视角 (Exo) 数据获取
        # 为了能够在 Late Fusion 中使用，我们同样返回 Exo 的字典形式数据
        vid_exo_feat = None
        if self.use_exo:
            search_dirs = []
            if self.exo_root_path and os.path.exists(self.exo_root_path):
                search_dirs.append(self.exo_root_path)
            if self.root_path and os.path.exists(self.root_path) and self.root_path not in search_dirs:
                search_dirs.append(self.root_path)

            exo_paths = []
            for sdir in search_dirs:

                exo_paths.extend(glob.glob(os.path.join(sdir, f"*{action_name}*exo*.npz")))
                exo_paths.extend(glob.glob(os.path.join(sdir, "exo", f"*{action_name}*.npz")))


            exo_paths = list(set(exo_paths))
            if not exo_paths:
                raise FileNotFoundError(f"No exo reference for {action_name!r} in {search_dirs}")
            exo_paths.sort()
            exo_path = np.random.choice(exo_paths)
            vid_exo_feat = self._load_features(os.path.abspath(exo_path))


        # 4. 构建并返回 GEV 专属的字典

        # 此处构建的字典直接对应模型 `GEVModel.forward(data)` 的输入需求
        data_dict = {
            # 视觉模态
            'video_feat': torch.from_numpy(vid_feat),
            'video_mask': torch.from_numpy(vid_mask),
            'video_len': torch.tensor(v_len, dtype=torch.long),

            # 文本模态
            'language_feat': torch.from_numpy(lan_feat),
            'language_mask': torch.from_numpy(lan_mask),
            'language_len': torch.tensor(l_len, dtype=torch.long),

            # 标签与CL连续学习需要的 Task ID
            'labels': torch.from_numpy(padded_labels),
            'target': torch.tensor(target, dtype=torch.long), # 原本 CL 的动作类别 Target

            # 额外透传信息
            'action_name': action_name,
            'is_ego': 'exo' not in record.path1.lower()
        }

        if vid_exo_feat is not None:
             data_dict['exo_video_feat'] = torch.from_numpy(vid_exo_feat)

        return data_dict
