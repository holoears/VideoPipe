// Copyright © 2026 holoears.
// SPDX-License-Identifier: Apache-2.0

#include "vp_regression_node.h"

#include <algorithm>
#include <cmath>

namespace vp_nodes {
    vp_regression_node::vp_regression_node(std::string node_name,
                                            std::string model_path,
                                            std::string model_config_path,
                                            std::string labels_path,
                                            int input_width,
                                            int input_height,
                                            int batch_size,
                                            std::vector<int> p_class_ids_applied_to,
                                            int min_width_applied_to,
                                            int min_height_applied_to,
                                            int crop_padding,
                                            float scale,
                                            cv::Scalar mean,
                                            cv::Scalar std,
                                            bool swap_rb,
                                            bool swap_chn) :
                                            vp_secondary_infer_node(node_name,
                                                                    model_path,
                                                                    model_config_path,
                                                                    labels_path,
                                                                    input_width,
                                                                    input_height,
                                                                    batch_size,
                                                                    p_class_ids_applied_to,
                                                                    min_width_applied_to,
                                                                    min_height_applied_to,
                                                                    crop_padding,
                                                                    scale,
                                                                    mean,
                                                                    std,
                                                                    swap_rb,
                                                                    swap_chn){
        this->initialized();
    }

    vp_regression_node::~vp_regression_node() {
        deinitialized();
    }

    void vp_regression_node::prepare(const std::vector<std::shared_ptr<vp_objects::vp_frame_meta>>& frame_meta_with_batch, std::vector<cv::Mat>& mats_to_infer) {
        assert(frame_meta_with_batch.size() == 1);

        auto& frame_meta = frame_meta_with_batch[0];

        for (int i = 0; i < frame_meta->targets.size(); i++) {
            auto& target = frame_meta->targets[i];

            if (!need_apply(target->primary_class_id, target->width, target->height)) {
                continue;
            }

            // Expand detection box to square ROI
            auto side = std::max(1.0f, (float)std::max(target->width, target->height));

            side = side * (1.0f + 2.0f * std::max(0.0f, pad_ratio));

            auto cx = target->x + target->width / 2.0f;
            auto cy = target->y + target->height / 2.0f;

            auto x1 = (int)std::round(cx - side / 2.0f);
            auto y1 = (int)std::round(cy - side / 2.0f);
            auto x2 = (int)std::round(cx + side / 2.0f);
            auto y2 = (int)std::round(cy + side / 2.0f);

            // Clip to frame
            x1 = std::max(x1, 0);
            y1 = std::max(y1, 0);
            x2 = std::min(x2, frame_meta->frame.cols);
            y2 = std::min(y2, frame_meta->frame.rows);

            if (x2 <= x1 || y2 <= y1) {
                continue;
            }

            mats_to_infer.push_back(frame_meta->frame(cv::Rect(x1, y1, x2 - x1, y2 - y1)));
        }
    }

    void vp_regression_node::postprocess(const std::vector<cv::Mat>& raw_outputs, const std::vector<std::shared_ptr<vp_objects::vp_frame_meta>>& frame_meta_with_batch) {
        assert(raw_outputs.size() > 0);
        assert(frame_meta_with_batch.size() == 1);

        auto& output = raw_outputs[0];

        assert(output.dims == 2);
        assert(output.cols == 1);

        auto count = output.rows;
        auto index = 0;

        auto& frame_meta = frame_meta_with_batch[0];

        for (int i = 0; i < count; i++) {
            for (int j = index; j < frame_meta->targets.size(); j++) {
                if (!need_apply(frame_meta->targets[j]->primary_class_id, frame_meta->targets[j]->width, frame_meta->targets[j]->height)) {
                    continue;
                }

                float reading = output.at<float>(i, 0);

                frame_meta->targets[j]->secondary_scores.push_back(reading);

                index = j + 1;
                break;
            }
        }
    }
}
