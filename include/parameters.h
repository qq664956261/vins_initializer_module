#pragma once

// #include <ros/ros.h>
#include <vector>
#include <eigen3/Eigen/Dense>
#include "utility/utility.h"
// #include <opencv2/opencv.hpp>
// #include <opencv2/core/eigen.hpp>
#include <fstream>

//feature tracker
// extern int ROW;
// extern int COL;
const int NUM_OF_CAM = 1;

extern int FOCAL_LENGTH;
extern std::string IMAGE_TOPIC;
extern std::string IMU_TOPIC;
extern std::string FISHEYE_MASK;
extern std::vector<std::string> CAM_NAMES;
extern int MAX_CNT;
extern int MIN_DIST;
// extern int WINDOW_SIZE;
extern int FREQ;
extern double F_THRESHOLD;
extern int SHOW_TRACK;
extern bool STEREO_TRACK;
extern int EQUALIZE;
extern int FISHEYE;
extern bool PUB_THIS_FRAME;

//estimator

// const double FOCAL_LENGTH = 460.0;
const int WINDOW_SIZE = 10;
// const int NUM_OF_CAM = 1;
const int NUM_OF_F = 1000;
//#define UNIT_SPHERE_ERROR

extern double INIT_DEPTH;
extern double MIN_PARALLAX;
extern int ESTIMATE_EXTRINSIC;

extern double ACC_N, ACC_W;
extern double GYR_N, GYR_W;

extern std::vector<Eigen::Matrix3d> RIC;
extern std::vector<Eigen::Vector3d> TIC;
extern Eigen::Vector3d G;

extern double BIAS_ACC_THRESHOLD;
extern double BIAS_GYR_THRESHOLD;
extern double SOLVER_TIME;
extern int NUM_ITERATIONS;
extern std::string EX_CALIB_RESULT_PATH;
extern std::string VINS_RESULT_PATH;
extern std::string IMU_TOPIC;
extern double TD;
extern double TR;
extern int ESTIMATE_TD;
extern int ROLLING_SHUTTER;
extern double ROW, COL;

/// 针孔内参（来自 yaml projection_parameters；供特征归一化与示例程序使用）
extern double PROJ_FX, PROJ_FY, PROJ_CX, PROJ_CY;

/// 若 >0，relativePose 里「归一化视差→像素视差」用此焦距（须与观测归一化所用 fx 一致）；否则用 FOCAL_LENGTH
extern double EFFECTIVE_FX_FOR_INIT;

/// 点云导出最大重投影阈值（像素）；yaml: pointcloud_reproj_thresh_px；命令行可覆盖
extern double POINTCLOUD_REPROJ_THRESH_PX;

/// 后向光流与首帧偏差阈值（像素）；≥500 表示不剔除。透视真投影序列宜关闭，纯图像平移序列可设 3–12
extern double POINTCLOUD_FB_THRESH_PX;

/// >0 且使用 gt_pixel_tracks 时：用「第 i 帧体/相机位姿 Ps=(i*step,0,0), R=I」做 DLT 三角化并导出（对齐合成 demo 真运动，避免单目 SfM 尺度/姿态偏差）
extern double POINTCLOUD_GT_PURE_TX_STEP_M;

/// 无 GT 像素轨迹时：重投影下限不低于该值（像素）；与前后向光流配合可把纯 LK 控制在十几 px 级
extern double POINTCLOUD_LK_REPROJ_FLOOR_PX;

/// 无 GT 像素轨迹时：将点云按 ||Ps[last]-Ps[0]|| 对齐到该长度（米），仅尺度、非像素真值；合成平移 demo 可设为 (N-1)*step_m
extern double POINTCLOUD_LK_BASELINE_SCALE_M;

// void readParameters(ros::NodeHandle &n);

void readParameters(std::string config_file);

enum SIZE_PARAMETERIZATION
{
    SIZE_POSE = 7,
    SIZE_SPEEDBIAS = 9,
    SIZE_FEATURE = 1
};

enum StateOrder
{
    O_P = 0,
    O_R = 3,
    O_V = 6,
    O_BA = 9,
    O_BG = 12
};

enum NoiseOrder
{
    O_AN = 0,
    O_GN = 3,
    O_AW = 6,
    O_GW = 9
};
