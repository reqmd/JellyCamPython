CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -fPIC
RKNN_RUNTIME ?= /lib/librknnrt.so
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)

BUILD_DIR := build
LIBRARIES := libjelly_capture.so libjelly_cut.so libjelly_detection.so \
             libjelly_prepare.so libjelly_rknn.so libjelly_tracker.so

.PHONY: all clean $(LIBRARIES)
all: $(addprefix $(BUILD_DIR)/,$(LIBRARIES))

$(LIBRARIES): %: $(BUILD_DIR)/%

$(BUILD_DIR):
	mkdir -p "$@"

$(BUILD_DIR)/libjelly_capture.so: ksj_capture.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared $< -o "$@"

$(BUILD_DIR)/libjelly_cut.so: cut_bridge.cpp prepare_rgb.hpp input_geometry.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -shared $< $(OPENCV_LIBS) -o "$@"

$(BUILD_DIR)/libjelly_detection.so: detection.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared $< -o "$@"

$(BUILD_DIR)/libjelly_prepare.so: prepare_bridge.cpp prepare_rgb.hpp input_geometry.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -shared $< $(OPENCV_LIBS) -o "$@"

$(BUILD_DIR)/libjelly_rknn.so: cpp_rknn_bridge.cpp rknn_api.h $(RKNN_RUNTIME) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I. -shared $< "$(RKNN_RUNTIME)" -o "$@"

$(BUILD_DIR)/libjelly_tracker.so: tracker_bridge.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared $< -o "$@"

clean:
	rm -f $(addprefix $(BUILD_DIR)/,$(LIBRARIES)) $(BUILD_DIR)/*.o
