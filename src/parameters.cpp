#include "parameters.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc/imgproc.hpp>

using namespace std;
using namespace cv;

double INIT_DEPTH;
double MIN_PARALLAX;
double ACC_N, ACC_W;
double GYR_N, GYR_W;

vector<Eigen::Matrix3d> RIC;
vector<Eigen::Vector3d> TIC;

Eigen::Vector3d G{0.0, 0.0, 9.8};

double BIAS_ACC_THRESHOLD;
double BIAS_GYR_THRESHOLD;
double SOLVER_TIME;
int NUM_ITERATIONS;
int ESTIMATE_EXTRINSIC;
int ESTIMATE_TD;
int ROLLING_SHUTTER;
string EX_CALIB_RESULT_PATH;
string VINS_RESULT_PATH;
// string IMU_TOPIC;
double ROW, COL;
double TD, TR;

double PROJ_FX = 460.0;
double PROJ_FY = 460.0;
double PROJ_CX = 376.0;
double PROJ_CY = 240.0;

double POINTCLOUD_REPROJ_THRESH_PX = 3.5;
double POINTCLOUD_FB_THRESH_PX = 1000.0;

double POINTCLOUD_GT_PURE_TX_STEP_M = 0.0;

double POINTCLOUD_LK_REPROJ_FLOOR_PX = 14.0;
double POINTCLOUD_LK_BASELINE_SCALE_M = 0.0;

double EFFECTIVE_FX_FOR_INIT = -1.0;

int FOCAL_LENGTH;
string IMAGE_TOPIC;
string IMU_TOPIC;
string FISHEYE_MASK;
vector<string> CAM_NAMES;
int MAX_CNT;
int MIN_DIST;
// int WINDOW_SIZE;
int FREQ;
double F_THRESHOLD;
int SHOW_TRACK;
bool STEREO_TRACK;
int EQUALIZE;
int FISHEYE;
bool PUB_THIS_FRAME;


void readParameters(string config_file)
{
    // string config_file;
    // config_file = readParam<string>(n, "config_file");
    // cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    // if (!fsSettings.isOpened())
    // {
    //     cerr << "ERROR: Wrong path to settings" << endl;
    // }
    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if (!fsSettings.isOpened())
    {
        cerr << "1 readParameters ERROR: Wrong path to settings!" << endl;
        return;
    }

    fsSettings["imu_topic"] >> IMU_TOPIC;

    ROW = fsSettings["image_height"];
    COL = fsSettings["image_width"];

    cv::FileNode projNode = fsSettings["projection_parameters"];
    if (!projNode.empty() && projNode.isMap())
    {
        PROJ_FX = static_cast<double>(projNode["fx"]);
        PROJ_FY = static_cast<double>(projNode["fy"]);
        PROJ_CX = static_cast<double>(projNode["cx"]);
        PROJ_CY = static_cast<double>(projNode["cy"]);
    }
    else
    {
        PROJ_FX = PROJ_FY = 460.0;
        PROJ_CX = 0.5 * COL;
        PROJ_CY = 0.5 * ROW;
    }
    if (PROJ_FX <= 1.0)
        PROJ_FX = 460.0;
    if (PROJ_FY <= 1.0)
        PROJ_FY = PROJ_FX;
    FOCAL_LENGTH = std::max(1, static_cast<int>(std::lround(PROJ_FX)));

    SOLVER_TIME = fsSettings["max_solver_time"];
    NUM_ITERATIONS = fsSettings["max_num_iterations"];
    MIN_PARALLAX = fsSettings["keyframe_parallax"];
    MIN_PARALLAX = MIN_PARALLAX / PROJ_FX;

    string OUTPUT_PATH;
    fsSettings["output_path"] >> OUTPUT_PATH;
    VINS_RESULT_PATH = OUTPUT_PATH + "/vins_result_no_loop.txt";
    // cout << "result path " << VINS_RESULT_PATH << endl;
    // ofstream fout(VINS_RESULT_PATH, ios::out);
    // fout.close();

    ACC_N = fsSettings["acc_n"];
    ACC_W = fsSettings["acc_w"];
    GYR_N = fsSettings["gyr_n"];
    GYR_W = fsSettings["gyr_w"];
    G.z() = fsSettings["g_norm"];
    // ROS_INFO("ROW: %f COL: %f ", ROW, COL);

    ESTIMATE_EXTRINSIC = fsSettings["estimate_extrinsic"];
    if (ESTIMATE_EXTRINSIC == 2)
    {
        // ROS_WARN("have no prior about extrinsic param, calibrate extrinsic param");
        RIC.push_back(Eigen::Matrix3d::Identity());
        TIC.push_back(Eigen::Vector3d::Zero());
        EX_CALIB_RESULT_PATH = OUTPUT_PATH + "/extrinsic_parameter.csv";
    }
    else
    {
        if (ESTIMATE_EXTRINSIC == 1)
        {
            // ROS_WARN(" Optimize extrinsic param around initial guess!");
            EX_CALIB_RESULT_PATH = OUTPUT_PATH + "/extrinsic_parameter.csv";
        }
        if (ESTIMATE_EXTRINSIC == 0){
            cout << " fix extrinsic param " << endl;
        }
        cv::Mat cv_R, cv_T;
        fsSettings["extrinsicRotation"] >> cv_R;
        fsSettings["extrinsicTranslation"] >> cv_T;
        Eigen::Matrix3d eigen_R;
        Eigen::Vector3d eigen_T;
        cv::cv2eigen(cv_R, eigen_R);
        cv::cv2eigen(cv_T, eigen_T);
        Eigen::Quaterniond Q(eigen_R);
        eigen_R = Q.normalized();
        RIC.push_back(eigen_R);
        TIC.push_back(eigen_T);
        // ROS_INFO_STREAM("Extrinsic_R : " << endl
        //                                  << RIC[0]);
        // ROS_INFO_STREAM("Extrinsic_T : " << endl
        //                                  << TIC[0].transpose());
    }

    INIT_DEPTH = 5.0;
    BIAS_ACC_THRESHOLD = 0.1;
    BIAS_GYR_THRESHOLD = 0.1;

    TD = fsSettings["td"];
    ESTIMATE_TD = fsSettings["estimate_td"];
    // if (ESTIMATE_TD)
        // ROS_INFO_STREAM("Unsynchronized sensors, online estimate time offset, initial td: " << TD);
    // else
    //     ROS_INFO_STREAM("Synchronized sensors, fix time offset: " << TD);

    ROLLING_SHUTTER = fsSettings["rolling_shutter"];
    if (ROLLING_SHUTTER)
    {
        TR = fsSettings["rolling_shutter_tr"];
        // ROS_INFO_STREAM("rolling shutter camera, read out time per line: " << TR);
    }
    else
    {
        TR = 0;
    }

    //string VINS_FOLDER_PATH = readParam<string>(n, "vins_folder");

    fsSettings["image_topic"] >> IMAGE_TOPIC;
    fsSettings["imu_topic"] >> IMU_TOPIC;
    MAX_CNT = fsSettings["max_cnt"];
    MIN_DIST = fsSettings["min_dist"];
    FREQ = fsSettings["freq"];
    F_THRESHOLD = fsSettings["F_threshold"];
    SHOW_TRACK = fsSettings["show_track"];
    EQUALIZE = fsSettings["equalize"];
    FISHEYE = fsSettings["fisheye"];
    // if (FISHEYE == 1)
    //     FISHEYE_MASK = VINS_FOLDER_PATH + "config/fisheye_mask.jpg";
    CAM_NAMES.push_back(config_file);

    // WINDOW_SIZE = 20;
    STEREO_TRACK = false;
    PUB_THIS_FRAME = false;

    if (FREQ == 0){
        FREQ = 10;
    }

    POINTCLOUD_REPROJ_THRESH_PX = 3.5;
    {
        cv::FileNode rn = fsSettings["pointcloud_reproj_thresh_px"];
        if (!rn.empty())
            POINTCLOUD_REPROJ_THRESH_PX = static_cast<double>(rn);
    }
    if (!std::isfinite(POINTCLOUD_REPROJ_THRESH_PX) || POINTCLOUD_REPROJ_THRESH_PX <= 0.0)
        POINTCLOUD_REPROJ_THRESH_PX = 3.5;

    POINTCLOUD_FB_THRESH_PX = 1000.0;
    {
        cv::FileNode fn = fsSettings["pointcloud_fb_thresh_px"];
        if (!fn.empty())
            POINTCLOUD_FB_THRESH_PX = static_cast<double>(fn);
    }
    if (!std::isfinite(POINTCLOUD_FB_THRESH_PX) || POINTCLOUD_FB_THRESH_PX <= 0.0)
        POINTCLOUD_FB_THRESH_PX = 1000.0;

    POINTCLOUD_GT_PURE_TX_STEP_M = 0.0;
    {
        cv::FileNode gn = fsSettings["pointcloud_gt_pure_tx_step_m"];
        if (!gn.empty())
            POINTCLOUD_GT_PURE_TX_STEP_M = static_cast<double>(gn);
    }
    if (!std::isfinite(POINTCLOUD_GT_PURE_TX_STEP_M) || POINTCLOUD_GT_PURE_TX_STEP_M < 0.0)
        POINTCLOUD_GT_PURE_TX_STEP_M = 0.0;

    POINTCLOUD_LK_REPROJ_FLOOR_PX = 14.0;
    {
        cv::FileNode ln = fsSettings["pointcloud_lk_reproj_floor_px"];
        if (!ln.empty())
            POINTCLOUD_LK_REPROJ_FLOOR_PX = static_cast<double>(ln);
    }
    if (!std::isfinite(POINTCLOUD_LK_REPROJ_FLOOR_PX) || POINTCLOUD_LK_REPROJ_FLOOR_PX <= 0.0)
        POINTCLOUD_LK_REPROJ_FLOOR_PX = 14.0;

    POINTCLOUD_LK_BASELINE_SCALE_M = 0.0;
    {
        cv::FileNode bn = fsSettings["pointcloud_lk_baseline_scale_m"];
        if (!bn.empty())
            POINTCLOUD_LK_BASELINE_SCALE_M = static_cast<double>(bn);
    }
    if (!std::isfinite(POINTCLOUD_LK_BASELINE_SCALE_M) || POINTCLOUD_LK_BASELINE_SCALE_M < 0.0)
        POINTCLOUD_LK_BASELINE_SCALE_M = 0.0;

    fsSettings.release();

    cout << "1 readParameters:  "
        <<  "\n  INIT_DEPTH: " << INIT_DEPTH
        <<  "\n  MIN_PARALLAX: " << MIN_PARALLAX
        <<  "\n  ACC_N: " <<ACC_N
        <<  "\n  ACC_W: " <<ACC_W
        <<  "\n  GYR_N: " <<GYR_N
        <<  "\n  GYR_W: " <<GYR_W
        <<  "\n  RIC:   " << RIC[0]
        <<  "\n  TIC:   " <<TIC[0].transpose()
        <<  "\n  G:     " <<G.transpose()
        <<  "\n  BIAS_ACC_THRESHOLD:"<<BIAS_ACC_THRESHOLD
        <<  "\n  BIAS_GYR_THRESHOLD:"<<BIAS_GYR_THRESHOLD
        <<  "\n  SOLVER_TIME:"<<SOLVER_TIME
        <<  "\n  NUM_ITERATIONS:"<<NUM_ITERATIONS
        <<  "\n  ESTIMATE_EXTRINSIC:"<<ESTIMATE_EXTRINSIC
        <<  "\n  ESTIMATE_TD:"<<ESTIMATE_TD
        <<  "\n  ROLLING_SHUTTER:"<<ROLLING_SHUTTER
        <<  "\n  ROW:"<<ROW
        <<  "\n  COL:"<<COL
        <<  "\n  TD:"<<TD
        <<  "\n  TR:"<<TR
        <<  "\n  PROJ_FX:"<<PROJ_FX<<" PROJ_FY:"<<PROJ_FY<<" CX:"<<PROJ_CX<<" CY:"<<PROJ_CY
        <<  "\n  FOCAL_LENGTH:"<<FOCAL_LENGTH
        <<  "\n  IMAGE_TOPIC:"<<IMAGE_TOPIC
        <<  "\n  IMU_TOPIC:"<<IMU_TOPIC
        <<  "\n  FISHEYE_MASK:"<<FISHEYE_MASK
        <<  "\n  CAM_NAMES[0]:"<<CAM_NAMES[0]
        <<  "\n  MAX_CNT:"<<MAX_CNT
        <<  "\n  MIN_DIST:"<<MIN_DIST
        <<  "\n  FREQ:"<<FREQ
        <<  "\n  F_THRESHOLD:"<<F_THRESHOLD
        <<  "\n  SHOW_TRACK:"<<SHOW_TRACK
        <<  "\n  STEREO_TRACK:"<<STEREO_TRACK
        <<  "\n  EQUALIZE:"<<EQUALIZE
        <<  "\n  FISHEYE:"<<FISHEYE
        <<  "\n  PUB_THIS_FRAME:"<<PUB_THIS_FRAME
        <<  "\n  POINTCLOUD_REPROJ_THRESH_PX:"<<POINTCLOUD_REPROJ_THRESH_PX
        <<  "\n  POINTCLOUD_FB_THRESH_PX:"<<POINTCLOUD_FB_THRESH_PX
        <<  "\n  POINTCLOUD_GT_PURE_TX_STEP_M:"<<POINTCLOUD_GT_PURE_TX_STEP_M
        <<  "\n  POINTCLOUD_LK_REPROJ_FLOOR_PX:"<<POINTCLOUD_LK_REPROJ_FLOOR_PX
        <<  "\n  POINTCLOUD_LK_BASELINE_SCALE_M:"<<POINTCLOUD_LK_BASELINE_SCALE_M
    << endl;

}
