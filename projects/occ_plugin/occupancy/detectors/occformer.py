# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

import copy
from collections import OrderedDict
import torch
from mmcv.runner import force_fp32
from mmdet.models import DETECTORS
from mmdet3d.core import bbox3d2result
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from mmdet3d.models.builder import build_head, build_backbone, build_neck, build_fusion_layer
from .bevdepth import BEVDepth
from projects.mmdet3d_plugin.models.utils.grid_mask import GridMask


@DETECTORS.register_module()
class OccFormer(BEVDepth):
    """OccFormer.
    Args:
        video_test_mode (bool): Decide whether to use temporal information during inference.
    """

    def __init__(self,
                 use_grid_mask=False,
                 occ_fuser=None,
                 occ_encoder_backbone=None,
                 occ_encoder_neck=None,
                 occ_head=None,
                 fcos3d_bbox_head=None,
                 video_test_mode=False,
                 num_levels=None,
                 num_mono_levels=None,
                 mono_loss_weight=1.0,
                 frames=(0,),
                #  img_bev_depth=None,
                 **kwargs
                #  pts_voxel_layer=None,
                #  pts_voxel_encoder=None,
                #  pts_middle_encoder=None,
                #  pts_fusion_layer=None,
                #  img_backbone=None,
                #  pts_backbone=None,
                #  img_neck=None,
                #  pts_neck=None,
                #  pts_bbox_head=None,
                #  img_roi_head=None,
                #  img_rpn_head=None,
                #  train_cfg=None,
                #  test_cfg=None,
                #  pretrained=None,
                 ):

        super(OccFormer, self).__init__(**kwargs)
        self.grid_mask = GridMask(
            True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask
        self.fp16_enabled = False
        assert not self.fp16_enabled  # not support fp16 yet
        # temporal
        self.video_test_mode = video_test_mode
        assert not self.video_test_mode  # not support video_test_mode yet

        self.record_time = False
        # fcos3d head
        self.fcos3d_bbox_head = build_head(fcos3d_bbox_head) if fcos3d_bbox_head else None
        # loss weight
        self.mono_loss_weight = mono_loss_weight

        # levels of features
        self.num_levels = num_levels
        self.num_mono_levels = num_mono_levels
        self.frames = frames
        # self.img_bev_depth = builder.build_neck(img_bev_depth) if img_bev_depth is not None else None
        self.occ_encoder_backbone = build_backbone(occ_encoder_backbone)
        self.occ_encoder_neck = build_neck(occ_encoder_neck)
        self.occ_fuser = build_fusion_layer(occ_fuser) if occ_fuser is not None else None
        self.occ_head = build_neck(occ_head) if occ_head is not None else None

    def image_encoder(self, img):
        imgs = img
        B, N, C, imH, imW = imgs.shape
        imgs = imgs.view(B * N, C, imH, imW)
        
        backbone_feats = self.img_backbone(imgs)
        if self.with_img_neck:
            x = self.img_neck(backbone_feats)
            if type(x) in [list, tuple]:
                x = x[0]
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        
        return {'x': x,
                'img_feats': [x.clone()]}
    
    @force_fp32()
    def occ_encoder(self, x):
        x = self.occ_encoder_backbone(x)
        x = self.occ_encoder_neck(x)
        return x
    
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        
        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()
                
        img_enc_feats = self.image_encoder(img[0])
        x = img_enc_feats['x']
        img_feats = img_enc_feats['img_feats']
        
        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['img_encoder'].append(t1 - t0)

        rots, trans, intrins, post_rots, post_trans, bda = img[1:7]
        
        mlp_input = self.img_view_transformer.get_mlp_input(rots, trans, intrins, post_rots, post_trans, bda)
        geo_inputs = [rots, trans, intrins, post_rots, post_trans, bda, mlp_input]
        
        x, depth = self.img_view_transformer([x] + geo_inputs)

        if self.record_time:
            torch.cuda.synchronize()
            t2 = time.time()
            self.time_stats['view_transformer'].append(t2 - t1)
        
        return x, depth, img_feats

    def extract_pts_feat(self, pts):
        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()
        voxels, num_points, coors = self.voxelize(pts)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        batch_size = coors[-1, 0] + 1
        pts_enc_feats = self.pts_middle_encoder(voxel_features, coors, batch_size)
        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['pts_encoder'].append(t1 - t0)
        
        pts_feats = pts_enc_feats['pts_feats']
        return pts_enc_feats['x'], pts_feats

    def extract_feat(self, points, img, img_metas, gt_occ=None, points_occ=None, is_training=False):
        """Extract features from images and points."""
        img_voxel_feats = None
        pts_voxel_feats, pts_feats = None, None
        depth, img_feats = None, None
        if img is not None:
            img_voxel_feats, depth, img_feats = self.extract_img_feat(img, img_metas)
        if points is not None:
            pts_voxel_feats, pts_feats = self.extract_pts_feat(points)

        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()

        if self.occ_fuser is not None:
            voxel_feats = self.occ_fuser(img_voxel_feats, pts_voxel_feats)
        else:
            assert (img_voxel_feats is None) or (pts_voxel_feats is None)
            voxel_feats = img_voxel_feats if pts_voxel_feats is None else pts_voxel_feats

        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['occ_fuser'].append(t1 - t0)

        voxel_feats_enc = self.occ_encoder(voxel_feats)
        if type(voxel_feats_enc) is not list:
            voxel_feats_enc = [voxel_feats_enc]

        if self.record_time:
            torch.cuda.synchronize()
            t2 = time.time()
            self.time_stats['occ_encoder'].append(t2 - t1)
        
        transform = img[1:8] if img is not None else None
        occ_feats = self.occ_head(
                                   voxel_feats=voxel_feats_enc, 
                                   # gt_occ,
                                   points=None, 
                                   img_metas=img_metas, 
                                   img_feats=img_feats, 
                                   pts_feats=pts_feats, 
                                   transform=transform
                                 )
        
        if is_training:
            losses = self.occ_head.loss(
                output_voxels=occ_feats['output_voxels'],
                output_voxels_fine=occ_feats['output_voxels_fine'],
                output_coords_fine=occ_feats['output_coords_fine'],
                target_voxels=gt_occ,
                target_points=points_occ,
                img_metas=img_metas,
                visible_mask=None,
            )
        else:
            losses = None

        # Uses output_voxels for transformers but output_voxels_fine and output_coords_fine can be used for loss calc
        return img_feats, occ_feats['output_voxels'], occ_feats['output_voxels_fine'], occ_feats['output_coords_fine'], losses

    def forward_pts_train(self,
                          pts_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None,
                          prev_bev=None):
        outs = self.pts_bbox_head(
            pts_feats, img_metas, prev_bev)
        loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs, img_metas=img_metas)
        return losses, outs

    def forward_mono_train(self, img_feats, mono_input_dict):
        """
        img_feats (list[Tensor]): 5-D tensor for each level, (B, N, C, H, W)
        gt_bboxes (list[list[Tensor]]): Ground truth bboxes for each image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
        gt_labels (list[list[Tensor]]): class indices corresponding to each box
        gt_bboxes_3d (list[list[[Tensor]]): 3D boxes ground truth with shape of
                (num_gts, code_size).
        gt_labels_3d (list[list[Tensor]]): same as gt_labels
        centers2d (list[list[Tensor]]): 2D centers on the image with shape of
                (num_gts, 2).
        depths (list[list[Tensor]]): Depth ground truth with shape of
                (num_gts, ).
        attr_labels (list[list[Tensor]]): Attributes indices of each box.
        img_metas (list[list[dict]]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
        ann_idx (list[list[idx]]): indicate which image has mono annotation.
        """
        bsz = img_feats[0].shape[0]
        num_lvls = len(img_feats)

        img_feats_select = [[] for lvl in range(num_lvls)]
        for lvl, img_feat in enumerate(img_feats):
            for i in range(bsz):
                img_feats_select[lvl].append(img_feat[i, mono_input_dict['mono_ann_idx'][i]])
            img_feats_select[lvl] = torch.cat(img_feats_select[lvl], dim=0)
        bsz_new = img_feats_select[0].shape[0]
        assert bsz == len(mono_input_dict['mono_input_dict'])
        input_dict = []
        for i in range(bsz):
            input_dict.extend(mono_input_dict['mono_input_dict'][i])
        assert bsz_new == len(input_dict)
        losses = self.fcos3d_bbox_head.forward_train(img_feats_select, input_dict)
        return losses

    def forward_dummy(self, img):
        dummy_metas = None
        return self.forward_test(img=img, img_metas=[[dummy_metas]])

    def forward(self, return_loss=True, **kwargs):
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)

    def obtain_history_bev(self, img_dict, img_metas_dict, point_dict=None):
        """Obtain history BEV features iteratively. To save GPU memory, gradients are not calculated.
        """
        # Modify: roll back to previous version for single frame
        is_training = self.training
        self.eval()
        prev_occ = OrderedDict({i: None for i in self.frames})
        with torch.no_grad():
            for t_i, t_p in zip(img_dict.keys(), point_dict.keys()):
                img = img_dict[t_i]
                pts = point_dict[t_p]
                img_metas = [img_metas_dict[t_i], ]
                img_feats, occ_feats, occ_voxels_fine, occ_coords, _ = self.extract_feat(points=pts, img=img, img_metas=img_metas, is_training=False)
                if self.num_levels:
                    occ_feats = occ_feats[:self.num_levels]
                occ = self.pts_bbox_head(occ_feats, img_metas, None, only_occ=True)
                prev_occ[t_i] = occ.detach()
        if is_training:
            self.train()
        return list(prev_occ.values())

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      img_inputs=None,
                      gt_occ=None,
                      gt_bboxes_ignore=None,
                      ego2global_translation=None,
                      ego2global_rotation=None,
                      lidar2ego_translation=None,
                      lidar2ego_rotation=None,
                      timestamp=None,
                      aug_param=None,
                      **mono_input_dict
                      #   visible_mask=None,
                      #   points_occ=None,
                      ):
        img_metas = OrderedDict(sorted(img_metas[0].items()))
        img_dict = {}
        point_dict = {}
        for ind, t in enumerate(img_metas.keys()):
            img_dict[t] = (
                            img_inputs[0][:, ind, ...], 
                            img_inputs[1][:, ind, ...], 
                            img_inputs[2][:, ind, ...], 
                            img_inputs[3][:, ind, ...], 
                            img_inputs[4][:, ind, ...], 
                            img_inputs[5][:, ind, ...], 
                            img_inputs[6][:, ind, ...]
                          )
            if points is not None:
                point_dict[t] = points[:, ind, ...]

        img = img_dict[0]
        img_dict.pop(0)
        if point_dict != {}:
            points = point_dict[0]
            point_dict.pop(0)
        else:
            raise ValueError(f'points {type(points)}')

        prev_img_metas = copy.deepcopy(img_metas)
        prev_img_metas.pop(0)
        prev_bev = self.obtain_history_bev(img_dict, prev_img_metas, point_dict)

        img_metas = [img_metas[0], ]

        losses = dict()
        img_feats, occ_feats, occ_voxels_fine, occ_coords, loss_occ = self.extract_feat(points=points, points_occ=None, gt_occ=gt_occ, img=img, img_metas=img_metas, is_training=True)
        losses.update(loss_occ)

        if self.num_levels is None:
            occ_feats = occ_feats[:self.num_levels]

        losses_pts, outs = self.forward_pts_train(occ_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore, prev_bev)
        losses.update(losses_pts)

        if self.fcos3d_bbox_head:
            feat = occ_feats
            if self.num_mono_levels is not None:
                feat = occ_feats[:self.num_mono_levels]
            losses_mono = self.forward_mono_train(img_feats=feat, mono_input_dict=mono_input_dict)
            for k, v in losses_mono.items():
                losses[f'{k}_mono'] = v * self.mono_loss_weight

        return losses

    def forward_test(self, img_metas, img_inputs=None, points=None, **kwargs):
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
        img_inputs = [img_inputs] if img_inputs is None else img_inputs
        new_prev_bev, bbox_results = self.simple_test(img_metas, img_inputs, points, prev_bev=None, **kwargs)
        return bbox_results

    def simple_test(self, img_metas, img_inputs=None, points=None, prev_bev=None, rescale=False, **kwargs):
        """Test function without augmentaiton."""
        img_metas = OrderedDict(sorted(img_metas[0].items()))
        img_dict = {}
        point_dict = {}
        for ind, t in enumerate(img_metas.keys()):
            img_dict[t] = (
                            img_inputs[0][:, ind, ...], 
                            img_inputs[1][:, ind, ...], 
                            img_inputs[2][:, ind, ...], 
                            img_inputs[3][:, ind, ...], 
                            img_inputs[4][:, ind, ...], 
                            img_inputs[5][:, ind, ...], 
                            img_inputs[6][:, ind, ...]
                          )
            if points is not None:
                point_dict[t] = points[:, ind, ...]
        
        img = img_dict[0]
        img_dict.pop(0)
        points = point_dict[0]
        point_dict.pop(0)

        prev_img_metas = copy.deepcopy(img_metas)
        prev_img_metas.pop(0)
        prev_bev = self.obtain_history_bev(img_dict, prev_img_metas, point_dict)

        img_metas = [img_metas[0], ]

        img_feats, occ_feats, occ_voxels_fine, occ_coords, _ = self.extract_feat(points, points_occ=None, img=img, img_metas=img_metas, is_training=False)
        if self.num_levels:
            occ_feats = occ_feats[:self.num_levels]

        new_prev_bev, bbox_pts = self.simple_test_pts(occ_feats, img_metas, prev_bev)

        bbox_list = [dict() for i in range(len(img_metas))]
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        return new_prev_bev, bbox_list

    def simple_test_pts(self, occ_feats,
                          img_metas,
                          prev_bev=None,
                          rescale=False): #, x, img_metas, prev_bev=None, rescale=False):
        """Test function"""
        outs = self.pts_bbox_head(occ_feats, img_metas, prev_bev)

        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas, rescale=rescale)
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        return outs['occ_embed'], bbox_results
