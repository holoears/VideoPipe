
#include <opencv2/imgproc.hpp>

#include "vp_gauge_value_osd_node.h"

namespace vp_nodes {
    
    vp_gauge_value_osd_node::vp_gauge_value_osd_node(std::string node_name, bool show_bbox): vp_node(node_name), show_bbox(show_bbox) {
        this->initialized();
    }
    
    vp_gauge_value_osd_node::~vp_gauge_value_osd_node() {
        deinitialized();
    }

    std::shared_ptr<vp_objects::vp_meta> vp_gauge_value_osd_node::handle_frame_meta(std::shared_ptr<vp_objects::vp_frame_meta> meta) {
        if (meta->osd_frame.empty()) {
            meta->osd_frame = meta->frame.clone();
        }
        auto& canvas = meta->osd_frame;

        // scan targets
        for (auto& target : meta->targets) {
            if (show_bbox) {
                cv::rectangle(canvas, cv::Rect(target->x, target->y, target->width, target->height), cv::Scalar(0, 255, 0), 2);
            }

            if (target->gauge_value >= 0) {
                auto text = vp_utils::string_format("reading: %.3f", target->gauge_value);
                constexpr int padding = 10;
                constexpr int thickness = 2;
                constexpr double font_scale = 0.6;
                int baseline = 0;
                auto text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);
                int text_x = std::max(padding, canvas.cols - text_size.width - padding);
                int text_y = std::max(text_size.height, canvas.rows - baseline - padding);
                cv::putText(canvas, text, cv::Point(text_x, text_y),
                            cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(0, 255, 0), thickness);
            }
        }

        return meta;
    }
}
