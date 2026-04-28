#include "vins_initializer/vins_initializer.h"

#include "parameters.h"

#include <iostream>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

#include "initial/initial_sfm.h"

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Quaterniond;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using std::cout;
using std::endl;
using std::make_pair;
using std::map;
using std::pair;
using std::vector;

bool VinsInitializer::tryInitialize(VinsInitContext &ctx, VinsInitOutput &out)
{
    out.success = false;
    out.request_margin_old = false;
    if (!initialStructure(ctx, out))
        return false;
    out.success = true;
    return true;
}

bool VinsInitializer::relativePose(VinsInitContext &ctx, Matrix3d &relative_R, Vector3d &relative_T, int &l)
{
    FeatureManager &f_manager = ctx.feature_manager;
    auto try_l = [&](int frame_i) -> bool {
        vector<pair<Vector3d, Vector3d>> corres = f_manager.getCorresponding(frame_i, WINDOW_SIZE);
        if (corres.size() <= 20)
            return false;
        double sum_parallax = 0;
        for (int j = 0; j < int(corres.size()); j++)
        {
            Vector2d pts_0(corres[j].first(0), corres[j].first(1));
            Vector2d pts_1(corres[j].second(0), corres[j].second(1));
            sum_parallax += (pts_0 - pts_1).norm();
        }
        double average_parallax = sum_parallax / int(corres.size());
        // 须与 Feature 里 (u-cx)/fx 的 fx 一致；仅 yaml 分辨率与实际图一致时 FOCAL_LENGTH≈PROJ_FX 才够
        const double focal = (EFFECTIVE_FX_FOR_INIT > 1.0) ? EFFECTIVE_FX_FOR_INIT
                                                           : (FOCAL_LENGTH > 0 ? static_cast<double>(FOCAL_LENGTH) : PROJ_FX);
        const double parallax_px = average_parallax * focal;
        const int gap = WINDOW_SIZE - frame_i;
        const double min_px = (gap <= 2) ? 0.5 : (gap <= 5) ? 8.0 : 30.0;
        if (parallax_px < min_px)
            return false;
        if (!ctx.motion_estimator.solveRelativeRT(corres, relative_R, relative_T))
            return false;
        l = frame_i;
        return true;
    };

    // 先近邻帧对（光流/真值轨迹下更一致），再尝试长基线
    for (int k = 0; k < WINDOW_SIZE; ++k)
    {
        if (try_l(WINDOW_SIZE - 1 - k))
            return true;
    }
    for (int i = 0; i < WINDOW_SIZE; ++i)
    {
        if (try_l(i))
            return true;
    }
    return false;
}

static void canonicalizeFirstPose(Vector3d *Ps, Matrix3d *Rs, int frame_count)
{
    Matrix3d R0t = Rs[0].transpose();
    Vector3d p0 = Ps[0];
    for (int i = 0; i <= frame_count; i++)
    {
        Ps[i] = R0t * (Ps[i] - p0);
        Rs[i] = R0t * Rs[i];
    }
}

bool VinsInitializer::visualOnlyFinalize(VinsInitContext &ctx)
{
    map<double, ImageFrame> &all_image_frame = ctx.all_image_frame;
    FeatureManager &f_manager = ctx.feature_manager;
    const int frame_count = ctx.frame_count;
    double *Headers = ctx.headers;

    for (int i = 0; i <= frame_count; i++)
    {
        Matrix3d Ri = all_image_frame[Headers[i]].R;
        Vector3d Pi = all_image_frame[Headers[i]].T;
        ctx.Ps[i] = Pi;
        ctx.Rs[i] = Ri;
        all_image_frame[Headers[i]].is_key_frame = true;
    }

    canonicalizeFirstPose(ctx.Ps, ctx.Rs, frame_count);

    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < dep.size(); i++)
        dep[i] = -1;
    f_manager.clearDepth(dep);

    Vector3d TIC_TMP[NUM_OF_CAM];
    for (int i = 0; i < NUM_OF_CAM; i++)
        TIC_TMP[i] = (i < static_cast<int>(TIC.size())) ? TIC[i] : Vector3d::Zero();
    ctx.ric[0] = ctx.R_ic0;
    f_manager.setRic(ctx.ric);
    f_manager.triangulate(ctx.Ps, &(TIC_TMP[0]), ctx.ric);

    for (auto &it_per_id : f_manager.feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
    }

    return true;
}

bool VinsInitializer::initialStructure(VinsInitContext &ctx, VinsInitOutput &out)
{
    out.request_margin_old = false;
    map<double, ImageFrame> &all_image_frame = ctx.all_image_frame;
    FeatureManager &f_manager = ctx.feature_manager;
    const int frame_count = ctx.frame_count;
    double *Headers = ctx.headers;

    Quaterniond Q[frame_count + 1];
    Vector3d T[frame_count + 1];
    map<int, Vector3d> sfm_tracked_points;
    vector<SFMFeature> sfm_f;
    for (auto &it_per_id : f_manager.feature)
    {
        int imu_j = it_per_id.start_frame - 1;
        SFMFeature tmp_feature;
        tmp_feature.state = false;
        tmp_feature.id = it_per_id.feature_id;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            Vector3d pts_j = it_per_frame.point;
            tmp_feature.observation.push_back(make_pair(imu_j, Eigen::Vector2d{pts_j.x(), pts_j.y()}));
        }
        sfm_f.push_back(tmp_feature);
    }
    Matrix3d relative_R;
    Vector3d relative_T;
    int l;
    if (!relativePose(ctx, relative_R, relative_T, l))
    {
        cout << "Not enough features or parallax; Move device around" << endl;
        return false;
    }
    GlobalSFM sfm;
    if (!sfm.construct(frame_count + 1, Q, T, l, relative_R, relative_T, sfm_f, sfm_tracked_points))
    {
        cout << "global SFM failed!" << endl;
        out.request_margin_old = true;
        return false;
    }

    map<double, ImageFrame>::iterator frame_it;
    map<int, Vector3d>::iterator it;
    frame_it = all_image_frame.begin();
    for (int i = 0; frame_it != all_image_frame.end(); frame_it++)
    {
        cv::Mat r, rvec, t, D, tmp_r;
        if ((frame_it->first) == Headers[i])
        {
            frame_it->second.is_key_frame = true;
            frame_it->second.R = Q[i].toRotationMatrix() * ctx.R_ic0.transpose();
            frame_it->second.T = T[i];
            i++;
            continue;
        }
        if ((frame_it->first) > Headers[i])
        {
            i++;
        }
        Matrix3d R_inital = (Q[i].inverse()).toRotationMatrix();
        Vector3d P_inital = -R_inital * T[i];
        cv::eigen2cv(R_inital, tmp_r);
        cv::Rodrigues(tmp_r, rvec);
        cv::eigen2cv(P_inital, t);

        frame_it->second.is_key_frame = false;
        vector<cv::Point3f> pts_3_vector;
        vector<cv::Point2f> pts_2_vector;
        for (auto &id_pts : frame_it->second.points)
        {
            int feature_id = id_pts.first;
            for (auto &i_p : id_pts.second)
            {
                it = sfm_tracked_points.find(feature_id);
                if (it != sfm_tracked_points.end())
                {
                    Vector3d world_pts = it->second;
                    cv::Point3f pts_3(world_pts(0), world_pts(1), world_pts(2));
                    pts_3_vector.push_back(pts_3);
                    Vector2d img_pts = i_p.second.head<2>();
                    cv::Point2f pts_2(img_pts(0), img_pts(1));
                    pts_2_vector.push_back(pts_2);
                }
            }
        }
        cv::Mat K = (cv::Mat_<double>(3, 3) << 1, 0, 0, 0, 1, 0, 0, 0, 1);
        if (pts_3_vector.size() < 6)
        {
            cout << "Not enough points for solve pnp pts_3_vector size " << pts_3_vector.size() << endl;
            return false;
        }
        if (!cv::solvePnP(pts_3_vector, pts_2_vector, K, D, rvec, t, 1))
        {
            cout << " solve pnp fail!" << endl;
            return false;
        }
        cv::Rodrigues(rvec, r);
        MatrixXd R_pnp, tmp_R_pnp;
        cv::cv2eigen(r, tmp_R_pnp);
        R_pnp = tmp_R_pnp.transpose();
        MatrixXd T_pnp;
        cv::cv2eigen(t, T_pnp);
        T_pnp = R_pnp * (-T_pnp);
        frame_it->second.R = R_pnp * ctx.R_ic0.transpose();
        frame_it->second.T = T_pnp;
    }

    if (visualOnlyFinalize(ctx))
        return true;
    cout << "visual finalize failed" << endl;
    return false;
}
