# Copyright (c) ModelScope Contributors. All rights reserved.
from swift.template import TemplateType
from swift.utils import get_env_args
from ..constant import MLLMModelType
from ..model_arch import ModelArch
from ..model_meta import ModelMeta
from ..register import ModelLoader, register_model


class ZDTaichu51Loader(ModelLoader):
    default_trust_remote_code = True

    def get_config(self, model_dir):
        config = super().get_config(model_dir)
        if getattr(config, 'image_resolution_mode', None) != 'nemotron_dynamic':
            raise ValueError('ZDTaichu5.1 requires a nemotron_dynamic whole-image checkpoint.')
        if getattr(config, 'video_pruning_rate', 0.) not in (None, 0, 0.):
            raise ValueError('ZDTaichu5.1 training requires video_pruning_rate=0.')
        if config.patch_size != 16 or config.downsample_ratio != .5 or config.ps_version != 'v2':
            raise ValueError('ZDTaichu5.1 requires 16px patches and v2 spatial merging with ratio 0.5.')
        if (config.img_context_token_id, config.video_context_token_id) != (248056, 248057):
            raise ValueError('Unexpected ZDTaichu5.1 image/video token IDs.')
        return config

    def get_processor(self, model_dir, config):
        processor = super().get_processor(model_dir, config)
        image = processor.image_processor
        image.min_num_patches = get_env_args('ZDTAICHU_MIN_NUM_PATCHES', int, image.min_num_patches)
        image.max_num_patches = get_env_args('ZDTAICHU_MAX_NUM_PATCHES', int, image.max_num_patches)
        if not 4 <= image.min_num_patches <= image.max_num_patches:
            raise ValueError('Expected 4 <= ZDTAICHU_MIN_NUM_PATCHES <= ZDTAICHU_MAX_NUM_PATCHES.')
        video = processor.video_processor
        video.video_fps = get_env_args('ZDTAICHU_VIDEO_FPS', float, video.video_fps)
        video.video_maxlen = get_env_args('ZDTAICHU_VIDEO_MAXLEN', int, video.video_maxlen)
        video.video_target_num_patches = get_env_args('ZDTAICHU_VIDEO_TARGET_NUM_PATCHES', int,
                                                      video.video_target_num_patches)
        if video.video_fps <= 0 or video.video_maxlen < 1 or video.video_target_num_patches < 4:
            raise ValueError('Invalid ZDTaichu5.1 video sampling or patch limits.')
        if video.video_temporal_patch_size != 2:
            raise ValueError('ZDTaichu5.1 requires two-frame video tubelets.')
        return processor


register_model(
    ModelMeta(
        MLLMModelType.zdtaichu5_1,
        [],
        ZDTaichu51Loader,
        template=TemplateType.zdtaichu5_1,
        model_arch=ModelArch.zdtaichu5_1,
        mcore_model_type='zdtaichu5_1',
        preserve_processor_files=True,
        architectures=['ZDTaichu5_1_ForConditionalGeneration'],
        additional_saved_files=[
            'configuration.py', 'modeling.py', 'cradio_config.py', 'cradio_model.py', 'processing.py',
            'image_processing.py', 'video_processing.py', 'dynamic_resolution.py', 'vision_features.py',
            'vision_utils.py', 'video_preprocessor_config.json', 'processor_config.json', 'chat_template.jinja'
        ],
        requires=['transformers>=5.17,<5.20', 'timm', 'decord'],
        tags=['vision', 'video'],
    ))
