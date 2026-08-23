  #include <onnxruntime_cxx_api.h>
  #include <opencv2/opencv.hpp>
  #include <iostream>
  #include <vector>
  #include <algorithm>
  #include <filesystem>
  #include <cmath>

  struct Detection {
      float x1, y1, x2, y2;
      int cls;
      float conf;
  };

  const char* CLASS_NAMES[] = {"blue3", "blue1", "bluesb", "red3", "red1", "redsb"};

  // ============ 核心：处理一帧 ============
  int processFrame(cv::Mat& img, Ort::Session& session, float conf_thresh) {
      const int target = 640;
      float scale = std::min((float)target / img.cols, (float)target / img.rows);
      int nw = (int)std::round(img.cols * scale);
      int nh = (int)std::round(img.rows * scale);
      cv::Mat resized;
      cv::resize(img, resized, cv::Size(nw, nh));
      cv::Mat canvas(target, target, CV_8UC3, cv::Scalar(114, 114, 114));
      resized.copyTo(canvas(cv::Rect(0, 0, nw, nh)));
      cv::cvtColor(canvas, canvas, cv::COLOR_BGR2RGB);
      canvas.convertTo(canvas, CV_32FC3, 1.0 / 255.0);

      cv::Mat blob = cv::dnn::blobFromImage(canvas);
      float* data = (float*)blob.data;
      std::vector<int64_t> input_shape = {1, 3, 640, 640};
      size_t n = 1 * 3 * 640 * 640;
      std::vector<float> input_data(data, data + n);
      Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
          mem, input_data.data(), n, input_shape.data(), input_shape.size());

      const char* input_name = "images";
      const char* output_name = "output0";
      auto output = session.Run(Ort::RunOptions{}, &input_name, &input_tensor, 1, &output_name, 1);

      float* out_data = output[0].GetTensorMutableData<float>();
      const int num_boxes = 8400;
      const int nc = 6;
      std::vector<Detection> dets;
      for (int j = 0; j < num_boxes; j++) {
          float cx = out_data[0 * num_boxes + j];
          float cy = out_data[1 * num_boxes + j];
          float w  = out_data[2 * num_boxes + j];
          float h  = out_data[3 * num_boxes + j];
          int best_cls = -1;
          float best_score = 0;
          for (int c = 0; c < nc; c++) {
              float s = out_data[(4 + c) * num_boxes + j];
              if (s > best_score) { best_score = s; best_cls = c; }
          }
          if (best_score >= conf_thresh) {
              dets.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best_cls, best_score});
          }
      }

      float nms_thresh = 0.45;
      std::sort(dets.begin(), dets.end(),
                [](const Detection& a, const Detection& b) { return a.conf > b.conf; });
      std::vector<bool> suppressed(dets.size(), false);
      std::vector<Detection> finals;
      for (size_t i = 0; i < dets.size(); i++) {
          if (suppressed[i]) continue;
          finals.push_back(dets[i]);
          for (size_t j = i + 1; j < dets.size(); j++) {
              if (suppressed[j]) continue;
              float ix1 = std::max(dets[i].x1, dets[j].x1);
              float iy1 = std::max(dets[i].y1, dets[j].y1);
              float ix2 = std::min(dets[i].x2, dets[j].x2);
              float iy2 = std::min(dets[i].y2, dets[j].y2);
              float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
              float area_i = (dets[i].x2 - dets[i].x1) * (dets[i].y2 - dets[i].y1);
              float area_j = (dets[j].x2 - dets[j].x1) * (dets[j].y2 - dets[j].y1);
              float iou = inter / (area_i + area_j - inter);
              if (iou > nms_thresh) suppressed[j] = true;
          }
      }

      int plate_count = 0;
      for (auto& d : finals) {
          float ox1 = d.x1 / scale, oy1 = d.y1 / scale;
          float ox2 = d.x2 / scale, oy2 = d.y2 / scale;

          cv::Mat roi = img(cv::Rect((int)ox1, (int)oy1, (int)(ox2-ox1), (int)(oy2-oy1))).clone();
          cv::rectangle(img, cv::Rect((int)ox1, (int)oy1, (int)(ox2-ox1), (int)(oy2-oy1)),
                        cv::Scalar(0, 255, 0), 2);

          // 在框上方写类别 + 置信度
          std::string label = std::string(CLASS_NAMES[d.cls]) + " " + std::to_string(d.conf);
          cv::putText(img, label, cv::Point((int)ox1, (int)oy1 - 5),
                      cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);

          float roi_scale = std::max(1.0f, 100.0f / std::min(roi.cols, roi.rows));
          cv::Mat roi_big;
          cv::resize(roi, roi_big, cv::Size(), roi_scale, roi_scale, cv::INTER_LINEAR);

          cv::Mat blur;
          cv::GaussianBlur(roi_big, blur, cv::Size(3, 3), 0);

          cv::Mat gray, binary;
          cv::cvtColor(blur, gray, cv::COLOR_BGR2GRAY);
          cv::threshold(gray, binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

          cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
          cv::Mat morph;
          cv::morphologyEx(binary, morph, cv::MORPH_OPEN, kernel);
          cv::morphologyEx(morph, morph, cv::MORPH_CLOSE, kernel);

          std::vector<std::vector<cv::Point>> contours;
          cv::findContours(morph, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

          std::vector<cv::RotatedRect> bars;
          for (auto& c : contours) {
              if (c.size() < 5) continue;
              cv::RotatedRect rr = cv::minAreaRect(c);
              float rw = rr.size.width, rh = rr.size.height;
              if (rw <= 0 || rh <= 0) continue;
              float aspect = std::max(rw, rh) / std::min(rw, rh);
              if (aspect > 1.8 && rw * rh > 30) bars.push_back(rr);
          }

          float cx, cy;
          if (bars.size() >= 2) {
              std::sort(bars.begin(), bars.end(),
                        [](const cv::RotatedRect& a, const cv::RotatedRect& b) {
                            return a.center.x < b.center.x; });
              cv::RotatedRect left = bars.front();
              cv::RotatedRect right = bars.back();

              cx = (left.center.x + right.center.x) / 2 / roi_scale + ox1;
              cy = (left.center.y + right.center.y) / 2 / roi_scale + oy1;

              cv::circle(img, cv::Point((int)(left.center.x / roi_scale + ox1),
                                        (int)(left.center.y / roi_scale + oy1)),
                         3, cv::Scalar(255, 0, 0), -1);
              cv::circle(img, cv::Point((int)(right.center.x / roi_scale + ox1),
                                        (int)(right.center.y / roi_scale + oy1)),
                         3, cv::Scalar(255, 0, 0), -1);
          } else {
              cx = (ox1 + ox2) / 2;
              cy = (oy1 + oy2) / 2;
          }
          cv::circle(img, cv::Point((int)cx, (int)cy), 5, cv::Scalar(0, 0, 255), -1);
          plate_count++;
      }
      return plate_count;
  }

  // ============ 图片模式 ============
  void processImage(const std::string& path, Ort::Session& session, float conf) {
      cv::Mat img = cv::imread(path);
      if (img.empty()) { std::cout << "读图失败: " << path << std::endl; return; }
      int cnt = processFrame(img, session, conf);
      std::cout << path << " 检测到 " << cnt << " 个装甲板" << std::endl;
      std::string name = path.substr(path.find_last_of('/') + 1);
      cv::imwrite("results/result_" + name, img);
  }

  // ============ 视频模式 ============
  void processVideo(const std::string& path, Ort::Session& session, float conf) {
      cv::VideoCapture cap(path);
      if (!cap.isOpened()) { std::cout << "无法打开视频: " << path << std::endl; return; }

      double video_fps = cap.get(cv::CAP_PROP_FPS);
      int delay = (video_fps > 0) ? (int)(1000.0 / video_fps) : 30;

      int frame_w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
      int frame_h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

      std::string outname = "results/result_" + path.substr(path.find_last_of('/') + 1);
      outname = outname.substr(0, outname.find_last_of('.')) + ".avi";
      cv::VideoWriter writer(outname, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                             video_fps, cv::Size(frame_w, frame_h));
      if (!writer.isOpened()) {
          std::cout << "⚠️ 输出视频创建失败" << std::endl;
      }
      std::cout << "处理视频: " << path << " (空格暂停, q退出, 输出: " << outname << ")" << std::endl;

      cv::Mat frame;
      while (cap.read(frame)) {
          double t0 = (double)cv::getTickCount();
          int cnt = processFrame(frame, session, conf);
          double t1 = (double)cv::getTickCount();

          double dt = (t1 - t0) / cv::getTickFrequency();
          double fps = 1.0 / dt;

          cv::putText(frame, "FPS: " + std::to_string((int)std::round(fps)),
                      cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
          cv::putText(frame, "Plates: " + std::to_string(cnt),
                      cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);

          writer.write(frame);
          cv::imshow("video", frame);

          int key = cv::waitKey(delay);
          if (key == 'q') break;
          if (key == ' ') {
              std::cout << "⏸ 已暂停，按空格继续，按 q 退出" << std::endl;
              while (true) {
                  int k2 = cv::waitKey(0);
                  if (k2 == ' ') break;
                  if (k2 == 'q' || k2 == 27) { writer.release(); cap.release(); cv::destroyAllWindows(); return; }
              }
          }
      }
      writer.release();
      cap.release();
      cv::destroyAllWindows();
      std::cout << "输出视频已保存: " << outname << std::endl;
  }

  // ============ 主函数（解析命令行参数）============
  int main(int argc, char** argv) {
      try {
          Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "rm_detect");
          Ort::SessionOptions opts;
          Ort::Session session(env, "best.onnx", opts);
          std::cout << "模型加载成功!" << std::endl;
          std::filesystem::create_directories("results");

          float conf = 0.25f;
          std::string source;

          for (int i = 1; i < argc; i++) {
              std::string arg = argv[i];
              if (arg == "--conf" && i + 1 < argc) {
                  conf = std::stof(argv[++i]);
              } else {
                  source = arg;
              }
          }
          std::cout << "置信度阈值: " << conf << std::endl;

          if (source.empty()) {
              std::vector<cv::String> paths;
              cv::glob("*.jpg", paths, false);
              std::cout << "找到 " << paths.size() << " 张图片" << std::endl;
              for (auto& p : paths) processImage(p, session, conf);
              std::cout << "全部处理完成!" << std::endl;
          } else {
              std::string ext = source.substr(source.find_last_of('.') + 1);
              std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
              bool is_img = (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp");
              if (is_img) {
                  processImage(source, session, conf);
              } else {
                  processVideo(source, session, conf);
              }
          }
      } catch (const Ort::Exception& e) {
          std::cerr << "错误: " << e.what() << std::endl;
          return -1;
      }
      return 0;
  }
