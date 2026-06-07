cmake_minimum_required(VERSION 3.16)
project(ncp_ltc_demo)

# 1. 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置架构为 x86_64 (Intel Mac)
set(CMAKE_OSX_ARCHITECTURES "x86_64")

# 2. 指定 LibTorch 根目录（改成你实际的解压路径）
set(CMAKE_PREFIX_PATH "./libtorch")

# 3. 查找 Torch 库
find_package(Torch REQUIRED)

# 4. 编译可执行文件
add_executable(demo main.cpp)

# 5. 链接 Torch 库
target_link_libraries(demo "${TORCH_LIBRARIES}")
target_include_directories(demo PRIVATE "${TORCH_INCLUDE_DIRS}")

# 避免 TORCH_STABLE_ONLY 和 TORCH_TARGET_VERSION 被定义
