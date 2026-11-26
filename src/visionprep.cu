#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kTileSize = 16;
constexpr int kSharedTileSize = kTileSize + 2;
constexpr int kThreadsPerBlock = kTileSize * kTileSize;
constexpr int kDefaultThreshold = 96;

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t status = (call);                                             \
    if (status != cudaSuccess) {                                             \
      throw std::runtime_error(std::string("CUDA error: ") +                \
                               cudaGetErrorString(status));                  \
    }                                                                        \
  } while (false)

enum class Operation {
  kGaussian,
  kSobel,
  kThreshold,
  kSharpen,
  kPipeline,
  kAll
};

struct Image {
  fs::path path;
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;
};

struct Options {
  fs::path input_dir;
  fs::path output_dir;
  int device = 0;
  int threshold = kDefaultThreshold;
  Operation operation = Operation::kAll;
};

struct OperationResult {
  std::string name;
  float kernel_milliseconds = 0.0f;
};

std::string ReadToken(std::istream& input) {
  std::string token;
  char character = '\0';

  while (input.get(character)) {
    if (std::isspace(static_cast<unsigned char>(character))) {
      continue;
    }
    if (character == '#') {
      input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      continue;
    }
    token.push_back(character);
    break;
  }

  while (input.get(character)) {
    if (std::isspace(static_cast<unsigned char>(character))) {
      break;
    }
    token.push_back(character);
  }
  if (token.empty()) {
    throw std::runtime_error("Unexpected end of PGM header");
  }
  return token;
}

Image LoadPgm(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Could not open image: " + path.string());
  }
  if (ReadToken(input) != "P5") {
    throw std::runtime_error("Expected binary P5 PGM image: " + path.string());
  }

  Image image;
  image.path = path;
  image.width = std::stoi(ReadToken(input));
  image.height = std::stoi(ReadToken(input));
  const int maximum_value = std::stoi(ReadToken(input));
  if (image.width < 3 || image.height < 3 || maximum_value != 255) {
    throw std::runtime_error("Invalid dimensions or bit depth: " +
                             path.string());
  }

  const std::size_t pixel_count = static_cast<std::size_t>(image.width) *
                                  static_cast<std::size_t>(image.height);
  image.pixels.resize(pixel_count);
  input.read(reinterpret_cast<char*>(image.pixels.data()),
             static_cast<std::streamsize>(pixel_count));
  if (input.gcount() != static_cast<std::streamsize>(pixel_count)) {
    throw std::runtime_error("Truncated pixel data: " + path.string());
  }
  return image;
}

void SavePgm(const fs::path& path, const std::uint8_t* pixels, int width,
             int height) {
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("Could not write output image: " + path.string());
  }
  output << "P5\n" << width << ' ' << height << "\n255\n";
  output.write(reinterpret_cast<const char*>(pixels),
               static_cast<std::streamsize>(width) * height);
  if (!output) {
    throw std::runtime_error("Failed while writing: " + path.string());
  }
}

std::string OperationName(Operation operation) {
  switch (operation) {
    case Operation::kGaussian:
      return "gaussian";
    case Operation::kSobel:
      return "sobel";
    case Operation::kThreshold:
      return "threshold";
    case Operation::kSharpen:
      return "sharpen";
    case Operation::kPipeline:
      return "denoise_sobel";
    case Operation::kAll:
      return "all";
  }
  throw std::runtime_error("Invalid operation");
}

Operation ParseOperation(const std::string& value) {
  if (value == "all") {
    return Operation::kAll;
  }
  if (value == "gaussian") {
    return Operation::kGaussian;
  }
  if (value == "sobel") {
    return Operation::kSobel;
  }
  if (value == "threshold") {
    return Operation::kThreshold;
  }
  if (value == "sharpen") {
    return Operation::kSharpen;
  }
  if (value == "denoise_sobel") {
    return Operation::kPipeline;
  }
  throw std::runtime_error("Unknown operation: " + value);
}

void PrintUsage(const char* program) {
  std::cout << "Usage: " << program
            << " --input DIR --output DIR [options]\n"
               "Options:\n"
               "  --operation all|gaussian|sobel|threshold|sharpen|denoise_sobel\n"
               "  --threshold N     Threshold level 0..255 (default 96)\n"
               "  --device N        CUDA device ordinal (default 0)\n"
               "  --help            Show this help\n"
               "Input must contain same-sized binary P5 PGM images.\n";
}

Options ParseArguments(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    if (argument == "--help" || argument == "-h") {
      PrintUsage(argv[0]);
      std::exit(0);
    }
    if (index + 1 >= argc) {
      throw std::runtime_error("Missing value for " + argument);
    }
    const std::string value(argv[++index]);
    if (argument == "--input") {
      options.input_dir = value;
    } else if (argument == "--output") {
      options.output_dir = value;
    } else if (argument == "--operation") {
      options.operation = ParseOperation(value);
    } else if (argument == "--threshold") {
      options.threshold = std::stoi(value);
    } else if (argument == "--device") {
      options.device = std::stoi(value);
    } else {
      throw std::runtime_error("Unknown argument: " + argument);
    }
  }

  if (options.input_dir.empty() || options.output_dir.empty()) {
    PrintUsage(argv[0]);
    throw std::runtime_error("Both --input and --output are required");
  }
  if (!fs::is_directory(options.input_dir)) {
    throw std::runtime_error("Input directory does not exist");
  }
  if (options.device < 0 || options.threshold < 0 || options.threshold > 255) {
    throw std::runtime_error("Device must be nonnegative and threshold 0..255");
  }
  return options;
}

__device__ std::uint8_t ClampByte(int value) {
  return static_cast<std::uint8_t>(max(0, min(255, value)));
}

template <Operation operation>
__global__ void FilterBatchKernel(const std::uint8_t* input,
                                  std::uint8_t* output, int width, int height,
                                  int threshold) {
  __shared__ std::uint8_t tile[kSharedTileSize][kSharedTileSize];

  const int image_index = blockIdx.z;
  const int block_x = static_cast<int>(blockIdx.x) * kTileSize;
  const int block_y = static_cast<int>(blockIdx.y) * kTileSize;
  const int thread_index = threadIdx.y * kTileSize + threadIdx.x;
  const int shared_element_count = kSharedTileSize * kSharedTileSize;
  const int pixels_per_image = width * height;
  const std::uint8_t* image = input + image_index * pixels_per_image;

  for (int element = thread_index; element < shared_element_count;
       element += kThreadsPerBlock) {
    const int shared_x = element % kSharedTileSize;
    const int shared_y = element / kSharedTileSize;
    const int global_x = max(0, min(width - 1, block_x + shared_x - 1));
    const int global_y = max(0, min(height - 1, block_y + shared_y - 1));
    tile[shared_y][shared_x] = image[global_y * width + global_x];
  }
  __syncthreads();

  const int x = block_x + threadIdx.x;
  const int y = block_y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const int output_index = image_index * pixels_per_image + y * width + x;
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output[output_index] = 0;
    return;
  }

  const int tile_x = threadIdx.x + 1;
  const int tile_y = threadIdx.y + 1;
  if constexpr (operation == Operation::kGaussian) {
    const int weighted_sum =
        tile[tile_y - 1][tile_x - 1] + 2 * tile[tile_y - 1][tile_x] +
        tile[tile_y - 1][tile_x + 1] + 2 * tile[tile_y][tile_x - 1] +
        4 * tile[tile_y][tile_x] + 2 * tile[tile_y][tile_x + 1] +
        tile[tile_y + 1][tile_x - 1] + 2 * tile[tile_y + 1][tile_x] +
        tile[tile_y + 1][tile_x + 1];
    output[output_index] = static_cast<std::uint8_t>((weighted_sum + 8) / 16);
  } else if constexpr (operation == Operation::kSobel) {
    const int gx = -tile[tile_y - 1][tile_x - 1] +
                   tile[tile_y - 1][tile_x + 1] -
                   2 * tile[tile_y][tile_x - 1] +
                   2 * tile[tile_y][tile_x + 1] -
                   tile[tile_y + 1][tile_x - 1] +
                   tile[tile_y + 1][tile_x + 1];
    const int gy = -tile[tile_y - 1][tile_x - 1] -
                   2 * tile[tile_y - 1][tile_x] -
                   tile[tile_y - 1][tile_x + 1] +
                   tile[tile_y + 1][tile_x - 1] +
                   2 * tile[tile_y + 1][tile_x] +
                   tile[tile_y + 1][tile_x + 1];
    output[output_index] = ClampByte(abs(gx) + abs(gy));
  } else if constexpr (operation == Operation::kThreshold) {
    output[output_index] = tile[tile_y][tile_x] >= threshold ? 255 : 0;
  } else if constexpr (operation == Operation::kSharpen) {
    const int neighbor_sum = tile[tile_y - 1][tile_x] +
                             tile[tile_y + 1][tile_x] +
                             tile[tile_y][tile_x - 1] +
                             tile[tile_y][tile_x + 1];
    output[output_index] =
        ClampByte(5 * tile[tile_y][tile_x] - neighbor_sum);
  }
}

template <Operation operation>
void LaunchFilter(const std::uint8_t* input, std::uint8_t* output, int width,
                  int height, int image_count, int threshold, dim3 grid,
                  dim3 block) {
  FilterBatchKernel<operation><<<grid, block>>>(input, output, width, height,
                                                threshold);
  CUDA_CHECK(cudaGetLastError());
  (void)image_count;
}

float RunOperation(Operation operation, const std::uint8_t* device_input,
                   std::uint8_t* device_temporary,
                   std::uint8_t* device_output, int width, int height,
                   int image_count, int threshold, dim3 grid, dim3 block) {
  cudaEvent_t start_event;
  cudaEvent_t stop_event;
  CUDA_CHECK(cudaEventCreate(&start_event));
  CUDA_CHECK(cudaEventCreate(&stop_event));
  CUDA_CHECK(cudaEventRecord(start_event));

  switch (operation) {
    case Operation::kGaussian:
      LaunchFilter<Operation::kGaussian>(device_input, device_output, width,
                                         height, image_count, threshold, grid,
                                         block);
      break;
    case Operation::kSobel:
      LaunchFilter<Operation::kSobel>(device_input, device_output, width,
                                      height, image_count, threshold, grid,
                                      block);
      break;
    case Operation::kThreshold:
      LaunchFilter<Operation::kThreshold>(device_input, device_output, width,
                                          height, image_count, threshold, grid,
                                          block);
      break;
    case Operation::kSharpen:
      LaunchFilter<Operation::kSharpen>(device_input, device_output, width,
                                        height, image_count, threshold, grid,
                                        block);
      break;
    case Operation::kPipeline:
      LaunchFilter<Operation::kGaussian>(device_input, device_temporary, width,
                                         height, image_count, threshold, grid,
                                         block);
      LaunchFilter<Operation::kSobel>(device_temporary, device_output, width,
                                      height, image_count, threshold, grid,
                                      block);
      break;
    case Operation::kAll:
      throw std::runtime_error("Internal error: all is not a single operation");
  }

  CUDA_CHECK(cudaEventRecord(stop_event));
  CUDA_CHECK(cudaEventSynchronize(stop_event));
  float elapsed_milliseconds = 0.0f;
  CUDA_CHECK(
      cudaEventElapsedTime(&elapsed_milliseconds, start_event, stop_event));
  CUDA_CHECK(cudaEventDestroy(start_event));
  CUDA_CHECK(cudaEventDestroy(stop_event));
  return elapsed_milliseconds;
}

std::vector<Operation> OperationsToRun(Operation operation) {
  if (operation != Operation::kAll) {
    return {operation};
  }
  return {Operation::kGaussian, Operation::kSobel, Operation::kThreshold,
          Operation::kSharpen, Operation::kPipeline};
}

int Run(const Options& options) {
  std::vector<fs::path> paths;
  for (const fs::directory_entry& entry :
       fs::directory_iterator(options.input_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
      paths.push_back(entry.path());
    }
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) {
    throw std::runtime_error("No .pgm input images found");
  }

  std::vector<Image> images;
  images.reserve(paths.size());
  for (const fs::path& path : paths) {
    images.push_back(LoadPgm(path));
  }
  const int width = images.front().width;
  const int height = images.front().height;
  for (const Image& image : images) {
    if (image.width != width || image.height != height) {
      throw std::runtime_error("All input images must have identical dimensions");
    }
  }

  const std::size_t pixels_per_image = static_cast<std::size_t>(width) * height;
  const std::size_t total_pixels = pixels_per_image * images.size();
  if (total_pixels >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Batch is too large for this implementation");
  }
  std::vector<std::uint8_t> host_input(total_pixels);
  std::vector<std::uint8_t> host_output(total_pixels);
  for (std::size_t image_index = 0; image_index < images.size();
       ++image_index) {
    std::copy(images[image_index].pixels.begin(),
              images[image_index].pixels.end(),
              host_input.begin() + image_index * pixels_per_image);
  }

  CUDA_CHECK(cudaSetDevice(options.device));
  cudaDeviceProp device_properties{};
  CUDA_CHECK(cudaGetDeviceProperties(&device_properties, options.device));
  std::uint8_t* device_input = nullptr;
  std::uint8_t* device_temporary = nullptr;
  std::uint8_t* device_output = nullptr;
  const std::size_t batch_bytes = total_pixels * sizeof(std::uint8_t);
  CUDA_CHECK(cudaMalloc(&device_input, batch_bytes));
  CUDA_CHECK(cudaMalloc(&device_temporary, batch_bytes));
  CUDA_CHECK(cudaMalloc(&device_output, batch_bytes));

  try {
    CUDA_CHECK(cudaMemcpy(device_input, host_input.data(), batch_bytes,
                          cudaMemcpyHostToDevice));
    const dim3 block(kTileSize, kTileSize);
    const dim3 grid((width + kTileSize - 1) / kTileSize,
                    (height + kTileSize - 1) / kTileSize,
                    static_cast<unsigned int>(images.size()));
    const std::vector<Operation> operations = OperationsToRun(options.operation);
    fs::create_directories(options.output_dir);
    std::ofstream metrics(options.output_dir / "image_metrics.csv");
    if (!metrics) {
      throw std::runtime_error("Could not create image_metrics.csv");
    }
    metrics << "operation,file,width,height,mean_intensity,edge_density,"
               "kernel_ms,throughput_mpix_s\n";
    std::vector<OperationResult> results;
    results.reserve(operations.size());

    for (Operation operation : operations) {
      const std::string operation_name = OperationName(operation);
      const float kernel_milliseconds = RunOperation(
          operation, device_input, device_temporary, device_output, width,
          height, static_cast<int>(images.size()), options.threshold, grid,
          block);
      results.push_back({operation_name, kernel_milliseconds});
      CUDA_CHECK(cudaMemcpy(host_output.data(), device_output, batch_bytes,
                            cudaMemcpyDeviceToHost));
      fs::path operation_dir = options.output_dir / operation_name;
      fs::create_directories(operation_dir);
      const double mega_pixels = static_cast<double>(total_pixels) / 1.0e6;
      const double throughput = kernel_milliseconds > 0.0f
                                    ? mega_pixels / (kernel_milliseconds / 1000.0)
                                    : 0.0;

      for (std::size_t image_index = 0; image_index < images.size();
           ++image_index) {
        const std::uint8_t* output_pixels =
            host_output.data() + image_index * pixels_per_image;
        const std::string file_name = images[image_index].path.stem().string();
        SavePgm(operation_dir / (file_name + "_" + operation_name + ".pgm"),
                output_pixels, width, height);
        std::uint64_t intensity_sum = 0;
        std::uint64_t edge_count = 0;
        for (std::size_t pixel_index = 0; pixel_index < pixels_per_image;
             ++pixel_index) {
          intensity_sum += output_pixels[pixel_index];
          edge_count += output_pixels[pixel_index] > 32 ? 1 : 0;
        }
        const double mean_intensity =
            static_cast<double>(intensity_sum) / pixels_per_image;
        const double edge_density =
            static_cast<double>(edge_count) / pixels_per_image;
        metrics << operation_name << ',' << file_name << ',' << width << ','
                << height << ',' << std::fixed << std::setprecision(4)
                << mean_intensity << ',' << edge_density << ','
                << kernel_milliseconds << ',' << throughput << '\n';
      }
    }

    std::cout << std::fixed << std::setprecision(3)
              << "GPU: " << device_properties.name << " (device "
              << options.device << ")\n"
              << "Batch: " << images.size() << " images, " << width << 'x'
              << height << " each, " << total_pixels << " pixels per filter\n"
              << "CUDA shared-memory tile: " << kTileSize << 'x' << kTileSize
              << " outputs plus one-pixel halo\n";
    for (const OperationResult& result : results) {
      const double throughput = result.kernel_milliseconds > 0.0f
                                    ? static_cast<double>(total_pixels) / 1.0e6 /
                                          (result.kernel_milliseconds / 1000.0)
                                    : 0.0;
      std::cout << "Operation " << result.name << ": "
                << result.kernel_milliseconds << " ms, " << throughput
                << " megapixels/s\n";
    }
    std::cout << "Output directory: " << options.output_dir.string() << '\n'
              << "Per-image metrics: "
              << (options.output_dir / "image_metrics.csv").string() << '\n';
  } catch (...) {
    cudaFree(device_input);
    cudaFree(device_temporary);
    cudaFree(device_output);
    throw;
  }

  CUDA_CHECK(cudaFree(device_input));
  CUDA_CHECK(cudaFree(device_temporary));
  CUDA_CHECK(cudaFree(device_output));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(ParseArguments(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
