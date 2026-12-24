 /*
 * ECE455/555 Project 2 - Image Brightening CUDA Program
 * 
 * This program takes a 24-bit BMP image, performs brightening operations, and outputs a modified image.
 * Operation 1: Basic brightening (darkens center, brightens edges)
 * Operation 2: Optimized version of Operation 1
 * Operation 3: Advanced optimization using pixel grouping
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#define CHANNELS 3  // RGB channels

// BMP file header structure
typedef struct {
    unsigned short type;              // Magic identifier
    unsigned int size;                // File size in bytes
    unsigned short reserved1;
    unsigned short reserved2;
    unsigned int offset;              // Offset to image data in bytes
} BMPHeader;

// BMP info header structure
typedef struct {
    unsigned int size;                // Header size in bytes
    int width, height;                // Width and height of image
    unsigned short planes;            // Number of color planes
    unsigned short bits;              // Bits per pixel
    unsigned int compression;         // Compression type
    unsigned int imagesize;           // Image size in bytes
    int xresolution, yresolution;     // Pixels per meter
    unsigned int ncolors;             // Number of colors
    unsigned int importantcolors;     // Important colors
} BMPInfoHeader;

// Function prototypes
int readBMP(const char* filename, unsigned char** imageData, BMPHeader* header, BMPInfoHeader* infoHeader);
int writeBMP(const char* filename, unsigned char* imageData, BMPHeader header, BMPInfoHeader infoHeader);

// Kernel for Operation 1: Basic brightening (naive approach)
__global__ void brightenImageOp1(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Check if within image bounds
    if (x < width && y < height) {
        int idx = (y * width + x) * CHANNELS;
        
        // Calculate pixel's distance from center (normalized to [0,1])
        float centerX = width / 2.0f;
        float centerY = height / 2.0f;
        
        // Calculate Euclidean distance
        float distX = (x - centerX) / centerX;
        float distY = (y - centerY) / centerY;
        float dist = sqrt(distX * distX + distY * distY);
        
        // Clamp distance to [0,1] range
        if (dist > 1.0f) dist = 1.0f;
        
        // Calculate multiplier (0.5 at center, 2.0 at edges)
        float multiplier = 0.5f + 1.5f * dist;
        
        // Apply multiplier to each color channel and saturate at 255
        for (int c = 0; c < CHANNELS; c++) {
            float newVal = input[idx + c] * multiplier;
            if (newVal > 255.0f) newVal = 255.0f;
            output[idx + c] = (unsigned char)newVal;
        }
    }
}

// Kernel for Operation 2: Optimized brightening (reduced float operations)
__global__ void brightenImageOp2(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Check if within image bounds
    if (x < width && y < height) {
        int idx = (y * width + x) * CHANNELS;
        
        // Calculate pixel's normalized squared distance from center 
        // Avoiding sqrt for performance
        int centerX = width / 2;
        int centerY = height / 2;
        
        // Using integer math for faster computation
        int diffX = x - centerX;
        int diffY = y - centerY;
        
        // Square the differences and normalize
        float normX = (float)(diffX * diffX) / (centerX * centerX);
        float normY = (float)(diffY * diffY) / (centerY * centerY);
        
        // Squared distance (avoid sqrt for performance)
        float dist2 = normX + normY;
        if (dist2 > 1.0f) dist2 = 1.0f;
        
        // Linear mapping of distance^2 to multiplier
        // Adjusted to give similar visual effect as Op1
        float multiplier = 0.5f + 1.5f * sqrtf(dist2);
        
        // Convert multiplier to fixed-point for faster computation
        // multiplier is in range [0.5, 2.0]
        int fixedMultiplier = (int)(multiplier * 128.0f); // 8-bit fixed point
        
        // Apply multiplier to each color channel using fixed-point math
        for (int c = 0; c < CHANNELS; c++) {
            int value = input[idx + c];
            // Multiply by fixed-point multiplier and shift right 7 bits (divide by 128)
            int newVal = (value * fixedMultiplier) >> 7;
            
            // Saturate at 255
            if (newVal > 255) newVal = 255;
            output[idx + c] = (unsigned char)newVal;
        }
    }
}

// Kernel for Operation 3: Advanced optimization with pre-computed multipliers
// Follows exactly the project description approach
__global__ void brightenImageOp3(unsigned char* input, unsigned char* output, 
                                 int width, int height, 
                                 float* blockMultipliers, int blockSize) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Check if within image bounds
    if (x < width && y < height) {
        int idx = (y * width + x) * CHANNELS;
        
        // Get the pre-computed multiplier for this block
        int blockX = x / blockSize;
        int blockY = y / blockSize;
        int blocksInRow = (width + blockSize - 1) / blockSize;
        int blockIdx = blockY * blocksInRow + blockX;
        
        // Get the pre-computed multiplier from CPU
        float multiplier = blockMultipliers[blockIdx];
        
        // Apply the multiplier to each channel (directly using float for simplicity)
        for (int c = 0; c < CHANNELS; c++) {
            float newVal = input[idx + c] * multiplier;
            // Saturate at 255
            if (newVal > 255.0f) newVal = 255.0f;
            output[idx + c] = (unsigned char)newVal;
        }
    }
}

int main(int argc, char** argv) {
    // Check command line arguments
    if (argc != 5) {
        printf("Usage: %s infilename outfilename ThrPerBlk Operation\n", argv[0]);
        return 1;
    }
    
    char* inFilename = argv[1];
    char* outFilename = argv[2];
    int threadsPerBlock = atoi(argv[3]);
    int operation = atoi(argv[4]);
    
    // Validate operation
    if (operation < 1 || operation > 3) {
        printf("Error: Operation must be 1, 2, or 3\n");
        return 1;
    }
    
    // Validate threads per block
    if (threadsPerBlock <= 0 || threadsPerBlock > 1024) {
        printf("Error: Threads per block must be between 1 and 1024\n");
        return 1;
    }
    
    // Read input BMP file
    unsigned char* h_inputImage = NULL;
    BMPHeader header;
    BMPInfoHeader infoHeader;
    
    if (!readBMP(inFilename, &h_inputImage, &header, &infoHeader)) {
        printf("Error: Failed to read BMP file %s\n", inFilename);
        return 1;
    }
    
    int width = infoHeader.width;
    int height = infoHeader.height;
    int imageSize = width * height * CHANNELS;
    
    printf("Image dimensions: %d x %d\n", width, height);
    
    // Allocate memory for output image
    unsigned char* h_outputImage = (unsigned char*)malloc(imageSize);
    if (!h_outputImage) {
        printf("Error: Failed to allocate memory for output image\n");
        free(h_inputImage);
        return 1;
    }
    
    // Allocate device memory
    unsigned char* d_inputImage;
    unsigned char* d_outputImage;
    
    cudaMalloc((void**)&d_inputImage, imageSize);
    cudaMalloc((void**)&d_outputImage, imageSize);
    
    // Copy input image to device
    cudaMemcpy(d_inputImage, h_inputImage, imageSize, cudaMemcpyHostToDevice);
    
    // Define grid dimensions
    int blockSideLen = (int)sqrt(threadsPerBlock);
    while (threadsPerBlock % blockSideLen != 0) {
        blockSideLen--;
    }
    int blockSideWidth = blockSideLen;
    int blockSideHeight = threadsPerBlock / blockSideLen;
    
    dim3 blockDim(blockSideWidth, blockSideHeight);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, 
                 (height + blockDim.y - 1) / blockDim.y);
    
    printf("Block dimensions: %d x %d\n", blockDim.x, blockDim.y);
    printf("Grid dimensions: %d x %d\n", gridDim.x, gridDim.y);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Record start time
    cudaEventRecord(start);
    
    // Execute the kernel based on operation
    if (operation == 1) {
        printf("Performing Operation 1: Basic brightening\n");
        brightenImageOp1<<<gridDim, blockDim>>>(d_inputImage, d_outputImage, width, height);
    }
    else if (operation == 2) {
        printf("Performing Operation 2: Optimized brightening\n");
        brightenImageOp2<<<gridDim, blockDim>>>(d_inputImage, d_outputImage, width, height);
    }
    else if (operation == 3) {
        printf("Performing Operation 3: Advanced optimized brightening\n");
        
        // Define block size for pre-computed multipliers
        int precompBlockSize = 32;  // 32x32 pixel blocks for multipliers
        int precompBlocksX = (width + precompBlockSize - 1) / precompBlockSize;
        int precompBlocksY = (height + precompBlockSize - 1) / precompBlockSize;
        int totalPrecompBlocks = precompBlocksX * precompBlocksY;
        
        printf("Using %d x %d multiplier blocks (%d total blocks)\n", 
               precompBlocksX, precompBlocksY, totalPrecompBlocks);
        
        // Allocate and calculate multipliers for each block
        float* h_blockMultipliers = (float*)malloc(totalPrecompBlocks * sizeof(float));
        
        // Calculate center coordinates
        float centerX = width / 2.0f;
        float centerY = height / 2.0f;
        
        // Pre-compute multipliers for each block
        for (int by = 0; by < precompBlocksY; by++) {
            for (int bx = 0; bx < precompBlocksX; bx++) {
                // Get center of this block
                float blockCenterX = bx * precompBlockSize + precompBlockSize / 2.0f;
                float blockCenterY = by * precompBlockSize + precompBlockSize / 2.0f;
                
                // Calculate normalized distance from image center
                float distX = (blockCenterX - centerX) / centerX;
                float distY = (blockCenterY - centerY) / centerY;
                float dist = sqrt(distX * distX + distY * distY);
                
                // Clamp distance to [0,1] range
                if (dist > 1.0f) dist = 1.0f;
                
                // Calculate multiplier (0.5 at center, 2.0 at edges)
                float multiplier = 0.5f + 1.5f * dist;
                
                // Store multiplier
                h_blockMultipliers[by * precompBlocksX + bx] = multiplier;
                
                // Debug: Print some of the multipliers
                if (by < 2 && bx < 2) {
                    printf("Block [%d,%d] multiplier: %f\n", bx, by, multiplier);
                }
            }
        }
        
        // Allocate device memory for block multipliers
        float* d_blockMultipliers;
        cudaMalloc((void**)&d_blockMultipliers, totalPrecompBlocks * sizeof(float));
        cudaMemcpy(d_blockMultipliers, h_blockMultipliers, totalPrecompBlocks * sizeof(float), cudaMemcpyHostToDevice);
        
        // Execute the kernel
        brightenImageOp3<<<gridDim, blockDim>>>(d_inputImage, d_outputImage, width, height, d_blockMultipliers, precompBlockSize);
        
        // Free memory
        free(h_blockMultipliers);
        cudaFree(d_blockMultipliers);
    }
    
    // Check for kernel errors
    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        printf("Kernel launch failed: %s\n", cudaGetErrorString(cudaStatus));
        free(h_inputImage);
        free(h_outputImage);
        cudaFree(d_inputImage);
        cudaFree(d_outputImage);
        return 1;
    }
    
    // Record stop time
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    // Calculate elapsed time
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);
    
    // Copy output image back to host
    cudaMemcpy(h_outputImage, d_outputImage, imageSize, cudaMemcpyDeviceToHost);
    
    // Write output BMP file
    if (!writeBMP(outFilename, h_outputImage, header, infoHeader)) {
        printf("Error: Failed to write BMP file %s\n", outFilename);
        free(h_inputImage);
        free(h_outputImage);
        cudaFree(d_inputImage);
        cudaFree(d_outputImage);
        return 1;
    }
    
    printf("Image processing completed successfully!\n");
    printf("Output image saved to %s\n", outFilename);
    
    // Free memory
    free(h_inputImage);
    free(h_outputImage);
    cudaFree(d_inputImage);
    cudaFree(d_outputImage);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}

// Read BMP file
int readBMP(const char* filename, unsigned char** imageData, BMPHeader* header, BMPInfoHeader* infoHeader) {
    FILE* file = fopen(filename, "rb");
    if (!file) {
        printf("Error: Cannot open file %s\n", filename);
        return 0;
    }
    
    // Read the file header
    fread(&header->type, sizeof(unsigned short), 1, file);
    fread(&header->size, sizeof(unsigned int), 1, file);
    fread(&header->reserved1, sizeof(unsigned short), 1, file);
    fread(&header->reserved2, sizeof(unsigned short), 1, file);
    fread(&header->offset, sizeof(unsigned int), 1, file);
    
    // Check if it's a BMP file
    if (header->type != 0x4D42) {  // 'BM' in little endian
        printf("Error: %s is not a BMP file\n", filename);
        fclose(file);
        return 0;
    }
    
    // Read the info header
    fread(&infoHeader->size, sizeof(unsigned int), 1, file);
    fread(&infoHeader->width, sizeof(int), 1, file);
    fread(&infoHeader->height, sizeof(int), 1, file);
    fread(&infoHeader->planes, sizeof(unsigned short), 1, file);
    fread(&infoHeader->bits, sizeof(unsigned short), 1, file);
    fread(&infoHeader->compression, sizeof(unsigned int), 1, file);
    fread(&infoHeader->imagesize, sizeof(unsigned int), 1, file);
    fread(&infoHeader->xresolution, sizeof(int), 1, file);
    fread(&infoHeader->yresolution, sizeof(int), 1, file);
    fread(&infoHeader->ncolors, sizeof(unsigned int), 1, file);
    fread(&infoHeader->importantcolors, sizeof(unsigned int), 1, file);
    
    // Check if it's a 24-bit BMP
    if (infoHeader->bits != 24) {
        printf("Error: Only 24-bit BMP files are supported\n");
        fclose(file);
        return 0;
    }
    
    // Calculate row size with padding
    int rowSize = ((infoHeader->width * infoHeader->bits / 8) + 3) & ~3;
    int unpaddedRowSize = infoHeader->width * CHANNELS;
    int imageSize = infoHeader->height * unpaddedRowSize;
    
    // Allocate memory for image data
    *imageData = (unsigned char*)malloc(imageSize);
    if (!*imageData) {
        printf("Error: Memory allocation failed\n");
        fclose(file);
        return 0;
    }
    
    // Move to the beginning of the image data
    fseek(file, header->offset, SEEK_SET);
    
    // Read the image data row by row, removing padding
    for (int y = 0; y < infoHeader->height; y++) {
        // BMP stores rows from bottom to top, so we invert y
        int invY = infoHeader->height - 1 - y;
        unsigned char* rowPtr = *imageData + invY * unpaddedRowSize;
        
        // Read the row
        fread(rowPtr, CHANNELS, infoHeader->width, file);
        
        // Skip padding bytes
        fseek(file, rowSize - unpaddedRowSize, SEEK_CUR);
    }
    
    fclose(file);
    return 1;
}

// Write BMP file
int writeBMP(const char* filename, unsigned char* imageData, BMPHeader header, BMPInfoHeader infoHeader) {
    FILE* file = fopen(filename, "wb");
    if (!file) {
        printf("Error: Cannot create file %s\n", filename);
        return 0;
    }
    
    // Calculate row size with padding
    int rowSize = ((infoHeader.width * infoHeader.bits / 8) + 3) & ~3;
    int unpaddedRowSize = infoHeader.width * CHANNELS;
    
    // Write the file header
    fwrite(&header.type, sizeof(unsigned short), 1, file);
    fwrite(&header.size, sizeof(unsigned int), 1, file);
    fwrite(&header.reserved1, sizeof(unsigned short), 1, file);
    fwrite(&header.reserved2, sizeof(unsigned short), 1, file);
    fwrite(&header.offset, sizeof(unsigned int), 1, file);
    
    // Write the info header
    fwrite(&infoHeader.size, sizeof(unsigned int), 1, file);
    fwrite(&infoHeader.width, sizeof(int), 1, file);
    fwrite(&infoHeader.height, sizeof(int), 1, file);
    fwrite(&infoHeader.planes, sizeof(unsigned short), 1, file);
    fwrite(&infoHeader.bits, sizeof(unsigned short), 1, file);
    fwrite(&infoHeader.compression, sizeof(unsigned int), 1, file);
    fwrite(&infoHeader.imagesize, sizeof(unsigned int), 1, file);
    fwrite(&infoHeader.xresolution, sizeof(int), 1, file);
    fwrite(&infoHeader.yresolution, sizeof(int), 1, file);
    fwrite(&infoHeader.ncolors, sizeof(unsigned int), 1, file);
    fwrite(&infoHeader.importantcolors, sizeof(unsigned int), 1, file);
    
    // Move to the beginning of the image data
    fseek(file, header.offset, SEEK_SET);
    
    // Create a row buffer with padding
    unsigned char* rowBuffer = (unsigned char*)malloc(rowSize);
    memset(rowBuffer, 0, rowSize);  // Fill with zeros (for padding)
    
    // Write the image data row by row, adding padding
    for (int y = 0; y < infoHeader.height; y++) {
        // BMP stores rows from bottom to top, so we invert y
        int invY = infoHeader.height - 1 - y;
        unsigned char* rowPtr = imageData + invY * unpaddedRowSize;
        
        // Copy row data to buffer
        memcpy(rowBuffer, rowPtr, unpaddedRowSize);
        
        // Write the row with padding
        fwrite(rowBuffer, 1, rowSize, file);
    }
    
    free(rowBuffer);
    fclose(file);
    return 1;
}