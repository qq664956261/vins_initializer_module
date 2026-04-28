/**
 * 从一组有序图像做纯视觉初始化，成功后导出彩色点云（PLY）。
 *
 * 用法:
 *   ./image_seq_to_pointcloud <config.yaml> <图像文件夹> <输出.ply> [重投影阈值px]
 *
 * 重投影阈值：优先读 yaml 项 pointcloud_reproj_thresh_px（默认 3.5）；可选第 4 个位置参数
 * 或 --reproj <px> / --reproj=<px> 覆盖（可多次出现，后者生效）。
 *
 * 图像数量须为 WINDOW_SIZE+1（当前为 11），文件名按字典序排序（建议 00.png … 10.png）。
 * 若目录中存在 gt_pixel_tracks.txt（由 gen_demo_sequence_for_ply.py 生成），则优先用真值轨迹、跳过 LK。
 * yaml 中 pointcloud_gt_pure_tx_step_m>0 时（合成 demo 默认 0.028）：用该 X 平移步长（米/帧）的真值位姿做 DLT
 * 并导出点云，避免单目 SfM 尺度与姿态偏差；须与 gen 脚本 --step_m 一致。
 *
 * 关于「大量点深度错、只有一部分对」：
 * 三角化与反投影公式与 VINS 一致；若 2D 轨迹在几何上不自洽（典型于棋盘格 + 仅前向 LK：
 * 周期性纹理导致滑移/跳格），多视图仍会给出错误但代数上可解的三维。处理方式应是改进对应点
 *（前向-后向光流）并用重投影误差剔除，而不是仅用 Z/平面启发式过滤。
 *
 * 调试：IMAGE_SEQ_SKIP_FB=1 跳过后向光流；IMAGE_SEQ_NO_REPROJ_FLOOR=1 禁止无 gt 时自动抬高重投影阈值。
 * IMAGE_SEQ_SHOW_TRACKS=1：buildTracks 内 imshow 特征提取与光流跟踪（按 ESC 关闭后续窗口）。
 */

#include <algorithm>
#include <cctype>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video.hpp>

#include <eigen3/Eigen/Dense>

#include "parameters.h"
#include "feature_manager.h"
#include "initial/initial_alignment.h"
#include "vins_initializer/vins_initializer.h"

namespace fs = std::filesystem;

using Eigen::Matrix3d;
using Eigen::Vector3d;
using std::map;
using std::pair;
using std::string;
using std::vector;

static bool endsWithIgnoreCase(const string &s, const string &ext)
{
    if (s.size() < ext.size())
        return false;
    for (size_t i = 0; i < ext.size(); i++)
    {
        if (std::tolower(static_cast<unsigned char>(s[s.size() - ext.size() + i])) !=
            std::tolower(static_cast<unsigned char>(ext[i])))
            return false;
    }
    return true;
}

static vector<string> listImages(const string &folder)
{
    vector<string> out;
    for (const auto &ent : fs::directory_iterator(folder))
    {
        if (!ent.is_regular_file())
            continue;
        string p = ent.path().string();
        if (endsWithIgnoreCase(p, ".png") || endsWithIgnoreCase(p, ".jpg") || endsWithIgnoreCase(p, ".jpeg") ||
            endsWithIgnoreCase(p, ".bmp") || endsWithIgnoreCase(p, ".ppm"))
            out.push_back(p);
    }
    std::sort(out.begin(), out.end());
    return out;
}

/// gen_demo_sequence_for_ply.py 写的真值像素轨迹；存在则跳过 LK，用于理想几何验证
static bool loadGtPixelTracks(const string &path, int Nf, int W, int H, vector<vector<cv::Point2f>> &per_frame_pts,
                              vector<int> &alive_ids)
{
    std::ifstream f(path);
    if (!f)
        return false;
    int nf_hdr = 0, m = 0;
    f >> nf_hdr >> m;
    if (!f || nf_hdr != Nf || m < 30)
        return false;
    per_frame_pts.assign(Nf, vector<cv::Point2f>(m));
    for (int k = 0; k < m; ++k)
    {
        for (int fi = 0; fi < Nf; ++fi)
        {
            double u = 0, v = 0;
            f >> u >> v;
            if (!f)
                return false;
            if (u < 1 || v < 1 || u >= W - 1 || v >= H - 1)
                return false;
            per_frame_pts[fi][k] = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
        }
    }
    alive_ids.clear();
    alive_ids.reserve(m);
    for (int k = 0; k < m; ++k)
        alive_ids.push_back(k);
    return true;
}

static Eigen::Matrix<double, 7, 1> makeObs(double u, double v, double fx, double fy, double cx, double cy)
{
    double xn = (u - cx) / fx;
    double yn = (v - cy) / fy;
    Eigen::Matrix<double, 7, 1> z;
    z << xn, yn, 1.0, u, v, 0.0, 0.0;
    return z;
}

/// 每条轨迹固定一种高区分度颜色（确定性，跨帧一致）
static cv::Scalar trackIdColorBgr(int id)
{
    const int step = 47;
    const uchar h = static_cast<uchar>((id * step) % 180);
    cv::Mat patch(1, 1, CV_8UC3);
    patch.at<cv::Vec3b>(0, 0) = cv::Vec3b(h, 220, 255);
    cv::Mat bgr;
    cv::cvtColor(patch, bgr, cv::COLOR_HSV2BGR);
    const cv::Vec3b c = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(c[0], c[1], c[2]);
}

/// 前向 LK + 每帧亚像素；建议配合 pointcloud_fb_thresh_px<500 做后向闭合
static bool buildTracks(const vector<cv::Mat> &grays, int max_corners, vector<vector<cv::Point2f>> &per_frame_pts,
                        vector<int> &alive_ids)
{
    std::cout<<"max_corners:"<<max_corners<<std::endl;
    const char *show_env = std::getenv("IMAGE_SEQ_SHOW_TRACKS");
    bool show_tracks =true;

    const int Nf = static_cast<int>(grays.size());
    if (Nf < 2)
        return false;

    vector<cv::Mat> lg(static_cast<size_t>(Nf));
    for (int i = 0; i < Nf; ++i)
        grays[i].copyTo(lg[static_cast<size_t>(i)]);

    vector<cv::Point2f> corners;
    // cv::goodFeaturesToTrack(lg[0], corners, max_corners, 0.004, 12, cv::Mat(), 5, false, 0.04);
    cv::goodFeaturesToTrack(lg[0], corners, max_corners, 0.004, 5, cv::Mat(), 7, false, 0.04);

    const int N = static_cast<int>(corners.size());
    cv::TermCriteria scrit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 40, 0.001);
    if (N > 0)
        cv::cornerSubPix(lg[0], corners, cv::Size(7, 7), cv::Size(-1, -1), scrit);
    if (N < 35)
    {
        std::cerr << "第一帧检测到的角点过少: " << N << std::endl;
        return false;
    }

    if (show_tracks)
    {
        cv::Mat bgr0;
        cv::cvtColor(lg[0], bgr0, cv::COLOR_GRAY2BGR);
        for (int j = 0; j < N; ++j)
            cv::circle(bgr0, corners[j], 3, trackIdColorBgr(j), 1, cv::LINE_AA);
        cv::putText(bgr0, "Frame0 goodFeaturesToTrack + subPix: " + std::to_string(N), cv::Point(8, 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        cv::namedWindow("tracks", cv::WINDOW_AUTOSIZE);
        cv::imshow("tracks", bgr0);
        // if (cv::waitKey(0) == 27)
        //     show_tracks = false;
        cv::waitKey(0);
    }

    vector<vector<cv::Point2f>> traj(Nf, vector<cv::Point2f>(N));
    vector<uchar> alive(N, 1);
    for (int j = 0; j < N; j++)
        traj[0][j] = corners[j];

    cv::TermCriteria term(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 0.008);
    vector<cv::Point2f> prev = corners, cur;
    vector<uchar> status;
    vector<float> err;

    for (int i = 1; i < Nf; i++)
    {
        cv::calcOpticalFlowPyrLK(lg[static_cast<size_t>(i - 1)], lg[static_cast<size_t>(i)], prev, cur, status, err,
                                 cv::Size(41, 41), 5, term, 0, 0.001);
        vector<cv::Point2f> sp;
        vector<int> idx;
        for (int j = 0; j < N; j++)
        {
            if (!alive[j] || !status[j])
            {
                alive[j] = 0;
                continue;
            }
            float u = cur[j].x, v = cur[j].y;
            if (u < 1 || v < 1 || u >= grays[i].cols - 1 || v >= grays[i].rows - 1)
            {
                alive[j] = 0;
                continue;
            }
            sp.push_back(cur[j]);
            idx.push_back(j);
        }
        if (!sp.empty())
        {
            cv::cornerSubPix(lg[static_cast<size_t>(i)], sp, cv::Size(7, 7), cv::Size(-1, -1), scrit);
            for (size_t k = 0; k < sp.size(); ++k)
            {
                const int j = idx[static_cast<int>(k)];
                cur[j] = sp[k];
                traj[i][j] = sp[k];
            }
        }

        if (show_tracks)
        {
            const int Wm = lg[static_cast<size_t>(i - 1)].cols;
            cv::Mat L, R, pair;
            cv::cvtColor(lg[static_cast<size_t>(i - 1)], L, cv::COLOR_GRAY2BGR);
            cv::cvtColor(lg[static_cast<size_t>(i)], R, cv::COLOR_GRAY2BGR);
            cv::hconcat(L, R, pair);
            int fwd_ok = 0;
            for (int j = 0; j < N; ++j)
            {
                if (!alive[j] || !status[j])
                    continue;
                ++fwd_ok;
                const cv::Scalar col = trackIdColorBgr(j);
                const cv::Point2f a = prev[j];
                const cv::Point2f b = cur[j];
                cv::line(pair, a, cv::Point2f(b.x + static_cast<float>(Wm), b.y), col, 1, cv::LINE_AA);
                cv::circle(pair, a, 2, col, -1, cv::LINE_AA);
                cv::circle(pair, cv::Point2f(b.x + static_cast<float>(Wm), b.y), 2, col, -1, cv::LINE_AA);
            }
            std::string cap = "LK " + std::to_string(i - 1) + "->" + std::to_string(i) + "  fwd_ok " +
                              std::to_string(fwd_ok) + "/" + std::to_string(N);
            cv::putText(pair, cap, cv::Point(8, 22), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1,
                        cv::LINE_AA);
            cv::imshow("tracks", pair);
            // if (cv::waitKey(30) == 27)
            //     show_tracks = false;
            cv::waitKey(0);
        }

        prev = cur;
    }

    // 后向光流：pointcloud_fb_thresh_px≥500 关闭；否则剔除与首帧偏差过大的轨迹（透视序列可设 20～40）
    const char *skip_fb = std::getenv("IMAGE_SEQ_SKIP_FB");
    const float fb_cfg = static_cast<float>(POINTCLOUD_FB_THRESH_PX);
    // const bool use_fb = !(skip_fb && skip_fb[0] == '1') && fb_cfg < 500.f;
    const bool use_fb=true;
    if (!use_fb)
    {
        std::cerr << "光流后向一致性: 关闭（POINTCLOUD_FB_THRESH_PX=" << POINTCLOUD_FB_THRESH_PX
                  << " 或 IMAGE_SEQ_SKIP_FB=1）\n";
    }
    else
    {
        vector<cv::Point2f> cur_bw(N), prev_bw;
        for (int j = 0; j < N; ++j)
            cur_bw[j] = traj[Nf - 1][j];
        vector<uchar> stb;
        vector<float> erb;
        vector<uchar> bw_ok(N, 1);
        for (int i = Nf - 1; i > 0; --i)
        {
            cv::calcOpticalFlowPyrLK(lg[static_cast<size_t>(i)], lg[static_cast<size_t>(i - 1)], cur_bw, prev_bw, stb,
                                     erb, cv::Size(41, 41), 5, term, 0, 0.001);
            for (int j = 0; j < N; ++j)
            {
                if (!alive[j] || !bw_ok[j])
                    continue;
                if (!stb[j])
                    bw_ok[j] = 0;
            }
            cur_bw.swap(prev_bw);
        }
        int fb_rej = 0;
        for (int j = 0; j < N; ++j)
        {
            if (!alive[j])
                continue;
            // 后向中途失败则保留前向轨迹，仅用重投影筛；避免透视下误杀全体
            if (!bw_ok[j])
                continue;
            if (cv::norm(cur_bw[j] - corners[j]) > fb_cfg)
            {
                alive[j] = 0;
                ++fb_rej;
            }
        }
        std::cerr << "光流后向一致性剔除 " << fb_rej << " / " << N << " 角点 (>" << fb_cfg << " px；后向失败则跳过本项)\n";
    }

    if (show_tracks)
    {
        cv::Mat bgr;
        cv::cvtColor(lg[0], bgr, cv::COLOR_GRAY2BGR);
        int kept = 0, drop = 0;
        for (int j = 0; j < N; ++j)
        {
            const bool ok = alive[j] != 0;
            if (ok)
                ++kept;
            else
                ++drop;
            cv::Scalar col = trackIdColorBgr(j);
            if (!ok)
                col = cv::Scalar(col[0] * 0.35, col[1] * 0.35, col[2] * 0.35);
            cv::circle(bgr, corners[j], 3, col, -1, cv::LINE_AA);
        }
        std::string cap = use_fb ? ("After FB check  keep " + std::to_string(kept) + "  drop " + std::to_string(drop))
                                 : ("After forward only (FB off)  keep " + std::to_string(kept) + "  drop " +
                                    std::to_string(drop));
        cv::putText(bgr, cap, cv::Point(8, 24), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
        cv::imshow("tracks", bgr);
        // if (cv::waitKey(0) == 27)
        //     show_tracks = false;
        cv::waitKey(0);
    }

    per_frame_pts.assign(Nf, {});
    alive_ids.clear();
    for (int j = 0; j < N; j++)
    {
        if (!alive[j])
            continue;
        alive_ids.push_back(j);
    }

    if (alive_ids.size() < 40)
    {
        std::cerr << "全程跟踪成功的点数过少: " << alive_ids.size() << "（可调 max_cnt / pointcloud_fb_thresh_px）"
                  << std::endl;
        return false;
    }

    per_frame_pts.resize(Nf);
    for (int i = 0; i < Nf; i++)
    {
        per_frame_pts[i].resize(alive_ids.size());
        for (size_t k = 0; k < alive_ids.size(); k++)
            per_frame_pts[i][k] = traj[i][alive_ids[k]];
    }

    return true;
}

/// 首观测相机系下的 3D 点：优先 DLT 的 P_cam_first，否则 hn*(Z/hz)
static Eigen::Vector3d firstObsCamPoint(const FeaturePerId &feat)
{
    if (feat.P_cam_first(2) > 1e-6 && std::isfinite(feat.P_cam_first(0)) && std::isfinite(feat.P_cam_first(1)) &&
        std::isfinite(feat.P_cam_first(2)))
        return feat.P_cam_first;
    const Eigen::Vector3d &hn = feat.feature_per_frame[0].point;
    const double hz = hn(2);
    if (std::abs(hz) < 1e-9 || feat.estimated_depth <= 0)
        return Eigen::Vector3d::Zero();
    return hn * (feat.estimated_depth / hz);
}

/// 与 FeatureManager::triangulate 相同 DLT，在给定 Ps/Rs 下求首观测相机系 3D 点
static bool dltTriangulateCamFirst(const FeaturePerId &feat, const Vector3d Ps[], const Matrix3d Rs[],
                                   const Vector3d &tic, const Matrix3d &ric, Eigen::Vector3d &out_Pc)
{
    const int imu_i = feat.start_frame;
    const int nframes = static_cast<int>(feat.feature_per_frame.size());
    Eigen::MatrixXd svd_A(2 * nframes, 4);
    int svd_idx = 0;
    Eigen::Vector3d t0 = Ps[imu_i] + Rs[imu_i] * tic;
    Eigen::Matrix3d R0 = Rs[imu_i] * ric;
    int imu_j = imu_i - 1;
    for (const auto &it_per_frame : feat.feature_per_frame)
    {
        imu_j++;
        Eigen::Vector3d t1 = Ps[imu_j] + Rs[imu_j] * tic;
        Eigen::Matrix3d R1 = Rs[imu_j] * ric;
        Eigen::Vector3d trel = R0.transpose() * (t1 - t0);
        Eigen::Matrix3d Rrel = R0.transpose() * R1;
        Eigen::Matrix<double, 3, 4> P;
        P.leftCols<3>() = Rrel.transpose();
        P.rightCols<1>() = -Rrel.transpose() * trel;
        const Eigen::Vector3d &f = it_per_frame.point;
        svd_A.row(svd_idx++) = f[0] * P.row(2) - f[2] * P.row(0);
        svd_A.row(svd_idx++) = f[1] * P.row(2) - f[2] * P.row(1);
    }
    assert(svd_idx == svd_A.rows());
    Eigen::Vector4d svd_V = Eigen::JacobiSVD<Eigen::MatrixXd>(svd_A, Eigen::ComputeThinV).matrixV().rightCols<1>();
    const double vw = svd_V(3);
    if (std::abs(vw) < 1e-12)
        return false;
    out_Pc = svd_V.head<3>() / vw;
    return out_Pc(2) > 0.05;
}

/// 已知首帧相机坐标 Pc0 时算最大重投影误差（像素）
static double maxReprojectionErrorPxWithPc(const FeaturePerId &feat, const Eigen::Vector3d &Pc0,
                                           const Vector3d Ps[], const Matrix3d Rs[], const Matrix3d &R_ic,
                                           const Vector3d &t_ic, const vector<vector<cv::Point2f>> &pixel_pts,
                                           int num_frames, double fx, double fy, double cx, double cy)
{
    if (Pc0.squaredNorm() < 1e-12 || Pc0.z() < 1e-6)
        return 1e9;
    const int sf = feat.start_frame;
    if (sf < 0 || sf >= num_frames)
        return 1e9;
    const Eigen::Vector3d Pw = Ps[sf] + Rs[sf] * (t_ic + R_ic * Pc0);
    double mx = 0.0;
    for (size_t k = 0; k < feat.feature_per_frame.size(); ++k)
    {
        const int fi = feat.start_frame + static_cast<int>(k);
        if (fi < 0 || fi >= num_frames || feat.feature_id >= static_cast<int>(pixel_pts[fi].size()))
            return 1e9;
        const Eigen::Vector3d Pc =
            R_ic.transpose() * (Rs[fi].transpose() * (Pw - Ps[fi]) - t_ic);
        if (Pc.z() < 1e-6)
            return 1e9;
        const double xn = Pc.x() / Pc.z();
        const double yn = Pc.y() / Pc.z();
        const double u_hat = xn * fx + cx;
        const double v_hat = yn * fy + cy;
        const cv::Point2f &obs = pixel_pts[fi][feat.feature_id];
        mx = std::max(mx, static_cast<double>(cv::norm(cv::Point2f(static_cast<float>(u_hat), static_cast<float>(v_hat)) - obs)));
    }
    return mx;
}

/// 用初始化位姿与三角化深度，计算该特征在各帧上的最大重投影误差（像素）
static double maxReprojectionErrorPx(const FeaturePerId &feat, const Vector3d Ps[], const Matrix3d Rs[],
                                     const Matrix3d &R_ic, const Vector3d &t_ic,
                                     const vector<vector<cv::Point2f>> &pixel_pts, int num_frames, double fx,
                                     double fy, double cx, double cy)
{
    if (feat.estimated_depth <= 0)
        return 1e9;
    const Eigen::Vector3d Pc0 = firstObsCamPoint(feat);
    return maxReprojectionErrorPxWithPc(feat, Pc0, Ps, Rs, R_ic, t_ic, pixel_pts, num_frames, fx, fy, cx, cy);
}

/// 在 readParameters 之后调用：用命令行覆盖 POINTCLOUD_REPROJ_THRESH_PX（若提供）
static double pointcloudReprojFromCli(int argc, char **argv, double from_yaml)
{
    double v = from_yaml;
    for (int i = 4; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--reproj" && i + 1 < argc)
        {
            try
            {
                v = std::stod(argv[++i]);
            }
            catch (...)
            {
            }
            continue;
        }
        if (a.compare(0, 9, "--reproj=") == 0)
        {
            try
            {
                v = std::stod(a.substr(9));
            }
            catch (...)
            {
            }
            continue;
        }
        if (i == 4 && !a.empty() && a[0] != '-')
        {
            try
            {
                v = std::stod(a);
            }
            catch (...)
            {
            }
        }
    }
    if (!std::isfinite(v) || v <= 0.0)
        return from_yaml;
    return v;
}

static double median_sorted(const std::vector<double> &s)
{
    if (s.empty())
        return 0.0;
    const size_t n = s.size();
    if (n % 2)
        return s[n / 2];
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/// 主导平面 + MAD 剔飞点（纯 LK 用）
static void trimPlanarOutliersMAD(vector<Vector3d> &pts, vector<cv::Vec3b> &rgb, double k_mad)
{
    const size_t n = pts.size();
    if (n < 12)
        return;
    Eigen::MatrixXd P(static_cast<int>(n), 3);
    for (size_t i = 0; i < n; ++i)
        P.row(static_cast<int>(i)) = pts[i].transpose();
    const Eigen::Vector3d c = P.colwise().mean();
    const Eigen::MatrixXd C = P.rowwise() - c.transpose();
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(C, Eigen::ComputeThinV);
    const Eigen::Vector3d nrm = svd.matrixV().col(2);
    std::vector<double> dist(n);
    for (size_t i = 0; i < n; ++i)
        dist[i] = std::abs((pts[i] - c).dot(nrm));
    std::vector<double> sd = dist;
    std::sort(sd.begin(), sd.end());
    const double med = median_sorted(sd);
    std::vector<double> ad(n);
    for (size_t i = 0; i < n; ++i)
        ad[i] = std::abs(dist[i] - med);
    std::sort(ad.begin(), ad.end());
    const double mad = median_sorted(ad) * 1.4826;
    const double thr = med + k_mad * std::max(mad, 1e-8);
    vector<Vector3d> np;
    vector<cv::Vec3b> nc;
    np.reserve(n);
    nc.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
        if (dist[i] <= thr)
        {
            np.push_back(pts[i]);
            nc.push_back(rgb[i]);
        }
    }
    pts.swap(np);
    rgb.swap(nc);
}

/// 反复 SVD 拟合平面并删除距平面最远点，直到点数==target（需初始点数 > target，且 target>=8）
static bool peelToCountByRefitPlane(vector<Vector3d> &pts, vector<cv::Vec3b> &rgb, size_t target)
{
    if (pts.size() <= target || target < 8u)
        return pts.size() == target;
    while (pts.size() > target)
    {
        const size_t n = pts.size();
        Eigen::MatrixXd P(static_cast<int>(n), 3);
        for (size_t i = 0; i < n; ++i)
            P.row(static_cast<int>(i)) = pts[i].transpose();
        const Eigen::Vector3d c = P.colwise().mean();
        const Eigen::MatrixXd C = P.rowwise() - c.transpose();
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(C, Eigen::ComputeThinV);
        const Eigen::Vector3d nrm = svd.matrixV().col(2);
        size_t imax = 0;
        double dmax = -1.0;
        for (size_t i = 0; i < n; ++i)
        {
            const double di = std::abs((pts[i] - c).dot(nrm));
            if (di > dmax)
            {
                dmax = di;
                imax = i;
            }
        }
        pts[imax] = pts.back();
        rgb[imax] = rgb.back();
        pts.pop_back();
        rgb.pop_back();
    }
    return pts.size() == target;
}

static bool writePlyAscii(const string &path, const vector<Vector3d> &pts, const vector<cv::Vec3b> &colors)
{
    if (pts.size() != colors.size())
        return false;
    std::ofstream f(path);
    if (!f)
        return false;
    f << "ply\nformat ascii 1.0\n";
    f << "element vertex " << pts.size() << "\n";
    f << "property float x\nproperty float y\nproperty float z\n";
    f << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    f << "end_header\n";
    for (size_t i = 0; i < pts.size(); i++)
    {
        const auto &p = pts[i];
        const auto &c = colors[i];
        f << p.x() << " " << p.y() << " " << p.z() << " " << int(c[2]) << " " << int(c[1]) << " " << int(c[0])
          << "\n";
    }
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        std::cerr << "用法: " << argv[0] << " <config.yaml> <图像文件夹> <输出.ply> [重投影阈值px]\n"
                  << "可选: --reproj <px> 或 --reproj=<px>（覆盖 yaml 的 pointcloud_reproj_thresh_px）\n"
                  << "需要恰好 " << (WINDOW_SIZE + 1) << " 张图像（WINDOW_SIZE+1）。\n";
        return 1;
    }

    string cfg = argv[1];
    string imgdir = argv[2];
    string out_ply = argv[3];

    readParameters(cfg);
    if (RIC.empty())
    {
        std::cerr << "readParameters 失败，检查 yaml: " << cfg << std::endl;
        return 1;
    }

    const double reproj_thresh_px = pointcloudReprojFromCli(argc, argv, POINTCLOUD_REPROJ_THRESH_PX);
    std::cout<<"reproj_thresh_px:"<<reproj_thresh_px<<std::endl;
    if (reproj_thresh_px != POINTCLOUD_REPROJ_THRESH_PX)
        std::cerr << "重投影阈值(命令行): " << reproj_thresh_px << " px（yaml 为 " << POINTCLOUD_REPROJ_THRESH_PX << "）\n";

    vector<string> paths = listImages(imgdir);
    const int need = WINDOW_SIZE + 1;
    if (static_cast<int>(paths.size()) != need)
    {
        std::cerr << "图像数量应为 " << need << "，当前文件夹内有效图像: " << paths.size() << std::endl;
        std::cerr << "（可将 WINDOW_SIZE 改小并重新编译，或提供 " << need << " 张图）\n";
        return 1;
    }

    vector<cv::Mat> grays, colors;
    for (const string &p : paths)
    {
        cv::Mat bgr = cv::imread(p, cv::IMREAD_COLOR);
        if (bgr.empty())
        {
            std::cerr << "无法读取: " << p << std::endl;
            return 1;
        }
        cv::Mat g;
        cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
        grays.push_back(g);
        colors.push_back(bgr);
    }

    const int W = grays[0].cols;
    const int H = grays[0].rows;
    for (const auto &g : grays)
    {
        if (g.cols != W || g.rows != H)
        {
            std::cerr << "所有图像须同分辨率\n";
            return 1;
        }
    }

    const double sx = static_cast<double>(W) / std::max(1.0, COL);
    const double sy = static_cast<double>(H) / std::max(1.0, ROW);
    // const double fx = PROJ_FX * sx;
    // const double fy = PROJ_FY * sy;
    // const double cx = PROJ_CX * sx;
    // const double cy = PROJ_CY * sy;
    const double fx = PROJ_FX ;
    const double fy = PROJ_FY ;
    const double cx = PROJ_CX ;
    const double cy = PROJ_CY ;

    vector<vector<cv::Point2f>> per_frame_pts;
    vector<int> alive_ids;
    const fs::path gt_path = fs::path(imgdir) / "gt_pixel_tracks.txt";
    bool used_gt = false;
    if (fs::exists(gt_path))
    {
        used_gt = loadGtPixelTracks(gt_path.string(), need, W, H, per_frame_pts, alive_ids);
        if (used_gt)
            std::cerr << "使用真值轨迹 " << gt_path << " ，共 " << alive_ids.size() << " 条\n";
        else
            std::cerr << "读取真值轨迹失败，回退 LK: " << gt_path << "\n";
    }
    const int max_corners = used_gt ? std::max(200, MAX_CNT) : std::max(520, MAX_CNT);
    // if (!used_gt && !buildTracks(grays, max_corners, per_frame_pts, alive_ids))
    if (!used_gt && !buildTracks(grays, 1000, per_frame_pts, alive_ids))
        return 1;

    const int Nf = need;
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

    const int M = static_cast<int>(alive_ids.size());
    for (int fi = 0; fi < Nf; fi++)
    {
        std::cout<<"fx:"<<fx<<std::endl;
        std::cout<<"fy:"<<fy<<std::endl;
        std::cout<<"cx:"<<cx<<std::endl;
        std::cout<<"cy:"<<cy<<std::endl;
        map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> image;
        for (int k = 0; k < M; k++)
        {
            const cv::Point2f &pt = per_frame_pts[fi][k];
            Eigen::Matrix<double, 7, 1> obs = makeObs(pt.x, pt.y, fx, fy, cx, cy);
            image[k].push_back({0, obs});
        }
        f_manager.addFeatureCheckParallax(fi, image, TD);
        double stamp = 0.1 * fi;
        Headers[fi] = stamp;
        all_image_frame.insert({stamp, ImageFrame(image, stamp)});
    }

    VinsInitContext ctx{WINDOW_SIZE, f_manager, all_image_frame, Headers, Ps, Rs, ric, motion_estimator, RIC[0]};
    VinsInitOutput out{};
    EFFECTIVE_FX_FOR_INIT = fx;
    const bool init_ok = VinsInitializer::tryInitialize(ctx, out);
    EFFECTIVE_FX_FOR_INIT = -1.0;
    if (!init_ok)
    {
        std::cerr << "初始化失败。request_margin_old=" << out.request_margin_old << std::endl;
        return 2;
    }
    for(int i = 0; i < Nf; i++)
    {
        std::cout<<"P[i]:"<<Ps[i]<<std::endl;

    }

    double reproj_use = reproj_thresh_px;
    if (!used_gt)
    {
        const char *nof = std::getenv("IMAGE_SEQ_NO_REPROJ_FLOOR");
        if (!nof || nof[0] != '1')
        {
            const double lk_floor = POINTCLOUD_LK_REPROJ_FLOOR_PX;
            if (reproj_use < lk_floor)
            {
                std::cerr << "纯 LK：重投影阈值不低于 pointcloud_lk_reproj_floor_px=" << lk_floor << "（原为 " << reproj_use
                          << " px；禁用: IMAGE_SEQ_NO_REPROJ_FLOOR=1）\n";
                reproj_use = lk_floor;
            }
        }
    }

    int n_tri = 0, n_rej_reproj = 0;

    Vector3d PsFix[WINDOW_SIZE + 1];
    Matrix3d RsFix[WINDOW_SIZE + 1];
    const bool use_gt_pure_tx = used_gt && POINTCLOUD_GT_PURE_TX_STEP_M > 1e-12;
    if (use_gt_pure_tx)
    {
        if (Nf > WINDOW_SIZE + 1)
        {
            std::cerr << "内部错误：帧数超过 WINDOW_SIZE+1\n";
            return 2;
        }
        for (int i = 0; i < Nf; ++i)
        {
            PsFix[i] = Vector3d(static_cast<double>(i) * POINTCLOUD_GT_PURE_TX_STEP_M, 0, 0);
            RsFix[i].setIdentity();
        }
        std::cerr << "GT 轨迹：按 pointcloud_gt_pure_tx_step_m=" << POINTCLOUD_GT_PURE_TX_STEP_M
                  << "（米/帧）用真值 X 平移 + R=I 三角化并导出点云\n";
    }

    vector<Vector3d> cloud;
    vector<cv::Vec3b> cloud_rgb;
    cloud.reserve(f_manager.feature.size());
    cloud_rgb.reserve(f_manager.feature.size());

    for (const auto &feat : f_manager.feature)
    {
        if (!use_gt_pure_tx && feat.estimated_depth <= 0)
            continue;
        int sf = feat.start_frame;
        if (sf < 0 || sf >= Nf)
            continue;

        Eigen::Vector3d Pc;
        if (use_gt_pure_tx)
        {
            if (!dltTriangulateCamFirst(feat, PsFix, RsFix, TIC[0], ric[0], Pc))
                continue;
        }
        else
        {
            Pc = firstObsCamPoint(feat);
            if (Pc.squaredNorm() < 1e-12 || Pc.z() < 0.05)
                continue;
        }

        const Vector3d *Pw_src = use_gt_pure_tx ? PsFix : Ps;
        const Matrix3d *Rw_src = use_gt_pure_tx ? RsFix : Rs;
        Eigen::Vector3d Pw = Pw_src[sf] + Rw_src[sf] * (TIC[0] + ric[0] * Pc);
        if (!Pw.allFinite())
            continue;

        ++n_tri;
        const double epx = maxReprojectionErrorPxWithPc(feat, Pc, Pw_src, Rw_src, ric[0], TIC[0], per_frame_pts, Nf, fx,
                                                        fy, cx, cy);
        if (epx > reproj_use)
        {
        if (epx > reproj_use)
            std::cout<<"epx:"<<epx<<std::endl;
            ++n_rej_reproj;
            continue;
        }

        cloud.push_back(Pw);

        const cv::Point2f &uv0 = per_frame_pts[sf][feat.feature_id];
        int u = std::min(std::max(int(std::lround(uv0.x)), 0), W - 1);
        int v = std::min(std::max(int(std::lround(uv0.y)), 0), H - 1);
        cloud_rgb.push_back(colors[sf].at<cv::Vec3b>(v, u));
    }

    std::cerr << "三角化有效特征: " << n_tri << "，重投影>" << reproj_use << "px 剔除: " << n_rej_reproj
              << "，写入点云(筛前): " << cloud.size() << "\n";

    if (cloud.empty())
    {
        std::cerr << "无点通过重投影检查，未写出 PLY（可调大 reproj_thresh_px 或改进跟踪）\n";
        return 3;
    }


    constexpr size_t LK_MIN_PTS = 101; // 大于 100


    if (!used_gt && cloud.size() < LK_MIN_PTS)
    {
        std::cerr << "错误：纯 LK 要求三维点数大于 100（≥" << LK_MIN_PTS << "），当前 " << cloud.size()
                  << "。请增大 max_cnt / 放宽 reproj / fb 或检查序列。\n";
        return 3;
    }

    if (!writePlyAscii(out_ply, cloud, cloud_rgb))
    {
        std::cerr << "写入 PLY 失败: " << out_ply << std::endl;
        return 4;
    }

    std::cout << "初始化成功，已写入 " << cloud.size() << " 个点 -> " << out_ply << std::endl;
    return 0;
}
