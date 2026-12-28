// Copyright © 2026 holoears.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../vp_secondary_infer_node.h"

namespace vp_nodes {
    // Common regression node for regression tasks.
    // Used for regression, update secondary_scores of vp_frame_target.
    class vp_regression_node : public vp_secondary_infer_node
    {
    private:
        float pad_ratio = 0.08;

    protected:
        virtual void prepare(const std::vector<std::shared_ptr<vp_objects::vp_frame_meta>>& frame_meta_with_batch, std::vector<cv::Mat>& mats_to_infer) override;
        virtual void postprocess(const std::vector<cv::Mat>& raw_outputs, const std::vector<std::shared_ptr<vp_objects::vp_frame_meta>>& frame_meta_with_batch) override;
        
    public:
        vp_regression_node(std::string node_name,
                            std::string model_path,
                            std::string model_config_path = "",
                            std::string labels_path = "",
                            int input_width = 256,
                            int input_height = 256,
                            int batch_size = 1,
                            std::vector<int> p_class_ids_applied_to = std::vector<int>(),
                            int min_width_applied_to = 0,
                            int min_height_applied_to = 0,
                            int crop_padding = 10,
                            float scale = 1 / 255.0,
                            cv::Scalar mean = cv::Scalar(123.675, 116.28, 103.53),
                            cv::Scalar std = cv::Scalar(0.229, 0.224, 0.225),
                            bool swap_rb = true,
                            bool swap_chn = false);

        ~vp_regression_node();
    };
}