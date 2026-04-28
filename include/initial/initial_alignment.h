#pragma once

#include <eigen3/Eigen/Dense>
#include <map>
#include <vector>

using namespace Eigen;

/**
 * 单目视觉初始化用图像帧（无 IMU / 预积分）
 */
class ImageFrame
{
  public:
    ImageFrame() = default;
    ImageFrame(const std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 7, 1>>>> &_points, double _t)
        : t{_t}, is_key_frame{false}
    {
        points = _points;
    }
    std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 7, 1>>>> points;
    double t;
    Matrix3d R;
    Vector3d T;
    bool is_key_frame;
};
