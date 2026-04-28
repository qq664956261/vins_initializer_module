#pragma once

/**
 * 纯视觉 VINS 滑窗初始化 — 输入/输出接口（无 IMU）
 */

#include <map>

#include <eigen3/Eigen/Dense>

#include "feature_manager.h"
#include "initial/initial_alignment.h"
#include "initial/solve_5pts.h"

#include "parameters.h"

/**
 * VinsInitContext — 视觉初始化输入
 *
 * | 字段 | 含义 |
 * |------|------|
 * | frame_count | 滑窗末端索引，须为 WINDOW_SIZE |
 * | feature_manager | 特征轨迹（构造时需传入与 Rs 同一数组的指针） |
 * | all_image_frame | 时间戳 → 图像帧（仅需 points；SfM/PnP 后写入 R、T） |
 * | headers | 滑窗各帧时间戳，长度 WINDOW_SIZE+1 |
 * | Ps, Rs | 滑窗位姿（体坐标系相对视觉世界系，成功后被写入） |
 * | ric | 相机相对 IMU/体 旋转 NUM_OF_CAM，会写 ric[0]=R_ic0 |
 * | motion_estimator | 五点法相对运动 |
 * | R_ic0 | 相机-体外参旋转（与标定 RIC[0] 一致） |
 */
struct VinsInitContext
{
    int frame_count;
    FeatureManager &feature_manager;
    std::map<double, ImageFrame> &all_image_frame;
    double *headers;
    Eigen::Vector3d *Ps;
    Eigen::Matrix3d *Rs;
    Eigen::Matrix3d *ric;
    MotionEstimator &motion_estimator;
    Eigen::Matrix3d R_ic0;
};

/**
 * VinsInitOutput — 视觉初始化输出
 *
 * | 字段 | 含义 |
 * |------|------|
 * | success | SfM + PnP + 三角化是否成功 |
 * | request_margin_old | 全局 SfM 失败时为 true |
 */
struct VinsInitOutput
{
    bool success = false;
    bool request_margin_old = false;
};
