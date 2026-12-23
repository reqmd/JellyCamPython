#include "prepare_rgb.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>

extern "C" int jelly_prepare_rgb_scaled(const uint8_t* source,int width,int height,
                                  size_t stride,uint8_t* output,int out_width,
                                  int out_height,double cap,char* error,size_t error_cap) {
    try {
        if(!source || !output || width<1 || height<1 || out_width<1 || out_height<1 ||
           width>4096 || height>4096 || out_width>4096 || out_height>4096 ||
           stride<static_cast<size_t>(width)*3)
            throw std::runtime_error("invalid image dimensions");
        cv::Mat bgr(height,width,CV_8UC3,const_cast<uint8_t*>(source),stride);
        cv::Mat rgb(out_height,out_width,CV_8UC3,output);
        jelly::prepare_rgb(bgr, rgb, cap);
        return 0;
    } catch(const std::exception& ex) {
        if(error && error_cap) std::snprintf(error,error_cap,"%s",ex.what());
        return -1;
    }
}

// Keep the original ABI for old callers.
extern "C" int jelly_prepare_rgb(const uint8_t* source,int width,int height,
                                  size_t stride,uint8_t* output,int out_width,
                                  int out_height,char* error,size_t error_cap) {
    return jelly_prepare_rgb_scaled(source,width,height,stride,output,out_width,
                                    out_height,0.0,error,error_cap);
}
