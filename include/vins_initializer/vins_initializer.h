#pragma once

#include "vins_initializer/vins_initializer_io.h"

/**
 * 纯视觉初始化：相对位姿 → 全局 SfM → 其余帧 PnP → 位姿写入滑窗 → 三角化特征深度
 */
class VinsInitializer
{
  public:
    static bool tryInitialize(VinsInitContext &ctx, VinsInitOutput &out);

  private:
    static bool relativePose(VinsInitContext &ctx, Eigen::Matrix3d &relative_R, Eigen::Vector3d &relative_T,
                             int &l);
    static bool initialStructure(VinsInitContext &ctx, VinsInitOutput &out);
    /// 从 ImageFrame 写回 Ps/Rs，第一帧位姿规范到 I，0，再三角化
    static bool visualOnlyFinalize(VinsInitContext &ctx);
};
