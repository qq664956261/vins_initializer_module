/**
 * 外部调用 vins_initializer 的示例：
 * 1) readParameters 加载相机/外参与 FOCAL_LENGTH、MIN_PARALLAX 等；
 * 2) 滑窗内填充 FeatureManager（与 VINS 相同 map 结构）与 all_image_frame；
 * 3) VinsInitializer::tryInitialize；
 * 4) 读取 Ps/Rs、特征 inverse depth、request_margin_old。
 *
 * 本文件用合成立体场景生成 11 帧轨迹，便于直接运行；真实系统请用光流/特征跟踪
 * 输出与 System.cpp 中 xyz_uv_velocity 一致：前 3 维为归一化平面坐标 (x, y, 1)。
 */

#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <vector>

#include <eigen3/Eigen/Dense>

#include "parameters.h"
#include "feature_manager.h"
#include "initial/initial_alignment.h"
#include "vins_initializer/vins_initializer.h"

using Eigen::Matrix3d;
using Eigen::Vector3d;
using std::map;
using std::pair;
using std::vector;

static Eigen::Matrix<double, 7, 1> makeObservation(double x_norm, double y_norm, double u_px, double v_px)
{
    Eigen::Matrix<double, 7, 1> z;
    z << x_norm, y_norm, 1.0, u_px, v_px, 0.0, 0.0;
    return z;
}

/// 简单针孔投影：相机坐标 Pc=(X,Y,Z), Z>0 → 归一化 (X/Z, Y/Z, 1) 与像素 (u,v)
static void project(const Vector3d &Pc, double fx, double fy, double cx, double cy, double &xn, double &yn,
                    double &u, double &v)
{
    double invz = 1.0 / Pc.z();
    xn = Pc.x() * invz;
    yn = Pc.y() * invz;
    u = fx * xn + cx;
    v = fy * yn + cy;
}

int main(int argc, char **argv)
{
    const char *cfg = (argc >= 2) ? argv[1] : "examples/demo_config.yaml";
    readParameters(std::string(cfg));
    if (RIC.empty())
    {
        std::cerr << "readParameters failed or RIC empty. Check yaml path: " << cfg << std::endl;
        return 1;
    }

    const int Nf = WINDOW_SIZE + 1;
    Matrix3d Rs[Nf];
    Vector3d Ps[Nf];
    for (int i = 0; i < Nf; i++)
    {
        Rs[i].setIdentity();
        Ps[i].setZero();
    }

    FeatureManager f_manager(Rs);
    MotionEstimator motion_estimator;
    Matrix3d ric[NUM_OF_CAM];
    ric[0] = RIC[0];

    map<double, ImageFrame> all_image_frame;
    double Headers[Nf];

    const double fx = PROJ_FX, fy = PROJ_FY, cx = PROJ_CX, cy = PROJ_CY;

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> ux(-0.8, 0.8), uy(-0.6, 0.6), uz(4.0, 8.0);
    const int Npt = 80;
    vector<Vector3d> landmarks(Npt);
    for (int k = 0; k < Npt; k++)
        landmarks[k] << ux(gen), uy(gen), uz(gen);

    const double baseline = 0.06;

    for (int fi = 0; fi < Nf; fi++)
    {
        Vector3d Cw(baseline * fi, 0.0, 0.0);
        Matrix3d Rcw = Matrix3d::Identity();

        map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> image;
        for (int k = 0; k < Npt; k++)
        {
            Vector3d Pw = landmarks[k];
            Vector3d Pc = Rcw * (Pw - Cw);
            if (Pc.z() <= 0.2)
                continue;
            double xn, yn, u, v;
            project(Pc, fx, fy, cx, cy, xn, yn, u, v);
            Eigen::Matrix<double, 7, 1> obs = makeObservation(xn, yn, u, v);
            image[k].push_back({0, obs});
        }

        f_manager.addFeatureCheckParallax(fi, image, TD);

        double stamp = 0.1 * fi;
        Headers[fi] = stamp;
        all_image_frame.insert({stamp, ImageFrame(image, stamp)});
    }

    VinsInitContext ctx{WINDOW_SIZE, f_manager, all_image_frame, Headers, Ps, Rs, ric, motion_estimator, RIC[0]};

    VinsInitOutput out{};
    bool ok = VinsInitializer::tryInitialize(ctx, out);

    std::cout << "tryInitialize: " << (ok ? "success" : "fail") << std::endl;
    std::cout << "request_margin_old (SfM 失败时由宿主做 margin old): " << out.request_margin_old << std::endl;

    if (!ok)
        return 2;

    std::cout << "\n--- 输出位姿 Ps[i], Rs[i]（第 0 帧已规范到 p=0, R=I）---\n";
    for (int i = 0; i < Nf; i++)
    {
        std::cout << "i=" << i << "  P=" << Ps[i].transpose() << "\n";
        std::cout << "       R=\n"
                  << Rs[i] << "\n";
    }

    std::cout << "\n--- 特征 inverse depth（FeatureManager::triangulate 结果）---\n";
    std::cout << "（estimated_depth 为沿射线深度；优化里常用 1/depth，见 getDepthVector）\n";
    for (const auto &feat : f_manager.feature)
    {
        if (feat.estimated_depth <= 0)
            continue;
        std::cout << "feature_id=" << feat.feature_id << " start_frame=" << feat.start_frame
                  << " estimated_depth=" << feat.estimated_depth << " frames=" << feat.feature_per_frame.size()
                  << "\n";
    }

    std::cout << "\n--- ImageFrame 中已写入的 R,T（与 Headers 对应）---\n";
    for (int i = 0; i < Nf; i++)
    {
        double t = Headers[i];
        const ImageFrame &fr = all_image_frame.at(t);
        std::cout << "t=" << t << " is_key=" << fr.is_key_frame << " T=" << fr.T.transpose() << "\n";
    }

    return 0;
}
