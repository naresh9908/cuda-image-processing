#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <png.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cerrno>
#include <cstring>

#pragma pack(push,1)
struct BMPFileHeader {
    uint16_t bfType;
    uint32_t bfSize;
    uint16_t bfRes1, bfRes2;
    uint32_t bfOffBits;
};
struct BMPInfoHeader {
    uint32_t biSize;
    int32_t  biWidth, biHeight;
    uint16_t biPlanes, biBitCount;
    uint32_t biCompression, biSizeImage;
    int32_t  biXPelsPerMeter, biYPelsPerMeter;
    uint32_t biClrUsed, biClrImportant;
};
#pragma pack(pop)

struct RGB { uint8_t r,g,b; };

//----------------------------------------------
// BMP I/O (24-bit)
//----------------------------------------------
bool readBMP(const char* fn, std::vector<RGB>& img, int& W, int& H) {
    FILE* f = fopen(fn,"rb"); if(!f) return false;
    BMPFileHeader fh; fread(&fh,1,sizeof(fh),f);
    if(fh.bfType!=0x4D42){ fclose(f); return false; }
    BMPInfoHeader ih; fread(&ih,1,sizeof(ih),f);
    W = ih.biWidth; H = abs(ih.biHeight);
    int rowP = (W*3 + 3) & ~3;
    img.resize(W*H);
    std::vector<uint8_t> row(rowP);
    for(int y=0; y<H; ++y) {
        fread(row.data(),1,rowP,f);
        int yy = (ih.biHeight>0 ? (H-1-y) : y);
        for(int x=0; x<W; ++x) {
            auto &c = img[yy*W + x];
            c.b = row[x*3+0];
            c.g = row[x*3+1];
            c.r = row[x*3+2];
        }
    }
    fclose(f);
    return true;
}

bool writeBMP(const char* fn, const std::vector<RGB>& img, int W, int H) {
    FILE* f = fopen(fn,"wb"); if(!f) return false;
    int rowP = (W*3 + 3) & ~3;
    uint32_t ds = uint32_t(rowP)*uint32_t(H);
    BMPFileHeader fh;
    fh.bfType    = 0x4D42;
    fh.bfRes1    = fh.bfRes2 = 0;
    fh.bfOffBits = sizeof(BMPFileHeader)+sizeof(BMPInfoHeader);
    fh.bfSize    = fh.bfOffBits + ds;
    fwrite(&fh,1,sizeof(fh),f);
    BMPInfoHeader ih;
    ih.biSize          = sizeof(ih);
    ih.biWidth         =  W;
    ih.biHeight        = -H; // top-down
    ih.biPlanes        = 1;
    ih.biBitCount      = 24;
    ih.biCompression   = 0;
    ih.biSizeImage     = ds;
    ih.biXPelsPerMeter = ih.biYPelsPerMeter = 0;
    ih.biClrUsed       = ih.biClrImportant = 0;
    fwrite(&ih,1,sizeof(ih),f);
    std::vector<uint8_t> row(rowP);
    for(int y=0; y<H; ++y) {
        memset(row.data(),255,rowP);
        for(int x=0; x<W; ++x) {
            auto &c = img[y*W + x];
            row[x*3+0] = c.b;
            row[x*3+1] = c.g;
            row[x*3+2] = c.r;
        }
        fwrite(row.data(),1,rowP,f);
    }
    fclose(f);
    return true;
}

//----------------------------------------------
// libpng helper: RGBA decode
//----------------------------------------------
bool readPNG_RGBA(const char* filename,
                  std::vector<uint8_t>& outRGBA,
                  int& width, int& height)
{
    FILE* fp = fopen(filename,"rb");
    if(!fp){
        fprintf(stderr,"Error opening '%s': %s\n", filename, strerror(errno));
        return false;
    }
    png_byte sig[8];
    fread(sig,1,8,fp);
    if(png_sig_cmp(sig,0,8)){
        fprintf(stderr,"Error: '%s' is not PNG\n", filename);
        fclose(fp);
        return false;
    }
    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING,
                                                 nullptr,nullptr,nullptr);
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if(setjmp(png_jmpbuf(png_ptr))){
        fprintf(stderr,"libpng error on '%s'\n", filename);
        png_destroy_read_struct(&png_ptr,&info_ptr,nullptr);
        fclose(fp);
        return false;
    }
    png_init_io(png_ptr,fp);
    png_set_sig_bytes(png_ptr,8);
    png_read_info(png_ptr,info_ptr);
    width  = png_get_image_width(png_ptr,info_ptr);
    height = png_get_image_height(png_ptr,info_ptr);
    png_byte color = png_get_color_type(png_ptr,info_ptr);
    png_byte depth = png_get_bit_depth(png_ptr,info_ptr);
    if(depth==16) png_set_strip_16(png_ptr);
    if(color==PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
    if(color==PNG_COLOR_TYPE_GRAY && depth<8) png_set_expand_gray_1_2_4_to_8(png_ptr);
    if(png_get_valid(png_ptr,info_ptr,PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png_ptr);
    if(color==PNG_COLOR_TYPE_RGB||color==PNG_COLOR_TYPE_GRAY||color==PNG_COLOR_TYPE_PALETTE)
        png_set_filler(png_ptr,0xFF,PNG_FILLER_AFTER);
    if(color==PNG_COLOR_TYPE_GRAY||color==PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png_ptr);
    png_read_update_info(png_ptr,info_ptr);
    outRGBA.resize(width*height*4);
    std::vector<png_bytep> rows(height);
    for(int y=0;y<height;++y) rows[y] = outRGBA.data() + 4*y*width;
    png_read_image(png_ptr,rows.data());
    png_destroy_read_struct(&png_ptr,&info_ptr,nullptr);
    fclose(fp);
    return true;
}

//----------------------------------------------
// GPU kernels for Parts A–C
//----------------------------------------------
__global__
void embedKernel(RGB* dst,const RGB* patch,
                 int W,int H,int pW,int pH,int offX,int offY,float thr)
{
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<pW && y<pH){
        int dx=offX+x, dy=offY+y;
        if(dx<0||dx>=W||dy<0||dy>=H) return;
        RGB p=patch[y*pW+x]; float s=p.r+p.g+p.b;
        if(s>0.f && (p.r/s)>thr) dst[dy*W+dx]=p;
    }
}

#define CEIL(a,b) (((a)+(b)-1)/(b))
__global__
void regionKernel(const RGB* img,uint8_t* regs,
                  int W,int H,int bs,float thr)
{
    int bx=blockIdx.x*blockDim.x+threadIdx.x;
    int by=blockIdx.y*blockDim.y+threadIdx.y;
    int nx=CEIL(W,bs), ny=CEIL(H,bs);
    if(bx<nx&&by<ny){
        int cnt=0, tot=0;
        for(int dy=0;dy<bs;++dy)for(int dx=0;dx<bs;++dx){
            int x=bx*bs+dx,y=by*bs+dy;
            if(x<W&&y<H){
                RGB c=img[y*W+x]; float s=c.r+c.g+c.b;
                if(s>0.f && (c.r/s)>thr) cnt++;
                tot++;
            }
        }
        regs[by*nx+bx] = (tot>0 && float(cnt)/tot>thr)?1:0;
    }
}

__global__
void clusterKernel(const uint8_t* regs,uint8_t* clu,int nx,int ny)
{
    int bx=blockIdx.x*blockDim.x+threadIdx.x;
    int by=blockIdx.y*blockDim.y+threadIdx.y;
    if(bx<nx&&by<ny){
        int sum=0;
        for(int ry=-1;ry<=1;++ry)for(int rx=-1;rx<=1;++rx){
            int x=bx+rx,y=by+ry;
            if(x>=0&&x<nx&&y>=0&&y<ny) sum+=regs[y*nx+x];
        }
        clu[by*nx+bx]=sum;
    }
}

void drawBox(std::vector<RGB>& img,int W,int H,
             int minX,int minY,int maxX,int maxY)
{
    const int t=8;
    for(int x=minX;x<=maxX;++x){
        for(int y=minY;y<minY+t&&y<=maxY;++y) img[y*W+x]={255,0,0};
        for(int y=maxY-t+1;y<=maxY;++y)    img[y*W+x]={255,0,0};
    }
    for(int y=minY;y<=maxY;++y){
        for(int x=minX;x<minX+t&&x<=maxX;++x) img[y*W+x]={255,0,0};
        for(int x=maxX-t+1;x<=maxX;++x)        img[y*W+x]={255,0,0};
    }
}

//----------------------------------------------
// main()
//----------------------------------------------
int main(int argc,char** argv)
{
    if(argc<4){
        printf(
          "Usage:\n"
          "  %s in.bmp outA.bmp 1 patch.bmp offX offY\n"
          "  %s in.bmp outB.bmp 2\n"
          "  %s in.bmp outC.bmp 3 AstroRed.bmp\n"
          "  %s in.bmp outD.bmp 4 patch.png offX offY\n",
          argv[0],argv[0],argv[0],argv[0]
        );
        return 1;
    }

    int W,H;
    std::vector<RGB> base;
    if(!readBMP(argv[1], base, W, H)){
        fprintf(stderr,"Error reading %s\n", argv[1]);
        return 1;
    }

    int op = atoi(argv[3]);
    size_t imgBytes = size_t(W)*H*sizeof(RGB);
    RGB* d_img = nullptr;
    if(op!=4){
        cudaMalloc(&d_img, imgBytes);
        cudaMemcpy(d_img, base.data(), imgBytes, cudaMemcpyHostToDevice);
    }

    // Setup CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    if(op==1){
        // Part A
        int pW,pH, offX=atoi(argv[5]), offY=atoi(argv[6]);
        std::vector<RGB> patch; readBMP(argv[4], patch, pW, pH);
        RGB* d_pt; cudaMalloc(&d_pt, size_t(pW)*pH*sizeof(RGB));
        cudaMemcpy(d_pt, patch.data(), size_t(pW)*pH*sizeof(RGB), cudaMemcpyHostToDevice);
        dim3 b1(16,16), g1((pW+15)/16,(pH+15)/16);

        cudaEventRecord(start);
        embedKernel<<<g1,b1>>>(d_img, d_pt, W,H,pW,pH,offX,offY,0.6f);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float msA; cudaEventElapsedTime(&msA, start, stop);
        printf("Part A kernel time: %.3f ms\n", msA);

        cudaFree(d_pt);
        std::vector<RGB> out(W*H);
        cudaMemcpy(out.data(), d_img, imgBytes, cudaMemcpyDeviceToHost);
        writeBMP(argv[2], out, W, H);
    }
    else if(op==2){
        // Part B
        int bs=16; float thr=0.7f;
        int nx=CEIL(W,bs), ny=CEIL(H,bs);
        uint8_t* d_regs; cudaMalloc(&d_regs, nx*ny);
        dim3 b2(8,8), g2((nx+7)/8,(ny+7)/8);

        cudaEventRecord(start);
        regionKernel<<<g2,b2>>>(d_img, d_regs, W,H,bs,thr);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float msB; cudaEventElapsedTime(&msB, start, stop);
        printf("Part B kernel time: %.3f ms\n", msB);

        std::vector<uint8_t> regs(nx*ny);
        cudaMemcpy(regs.data(), d_regs, nx*ny, cudaMemcpyDeviceToHost);
        cudaFree(d_regs);
        std::vector<RGB> out(W*H);
        for(int by=0; by<ny; ++by) for(int bx=0; bx<nx; ++bx){
            RGB c = regs[by*nx+bx] ? RGB{255,0,0} : RGB{255,255,255};
            for(int dy=0; dy<bs; ++dy) for(int dx=0; dx<bs; ++dx){
                int x=bx*bs+dx, y=by*bs+dy;
                if(x<W&&y<H) out[y*W+x] = c;
            }
        }
        writeBMP(argv[2], out, W, H);
    }
    else if(op==3){
        // Part C
        int bs=16;
        int nx=CEIL(W,bs), ny=CEIL(H,bs);
        std::vector<RGB> rm; readBMP(argv[4], rm, W, H);
        std::vector<uint8_t> mask(nx*ny);
        for(int by=0; by<ny; ++by) for(int bx=0; bx<nx; ++bx){
            int cx=bx*bs+bs/2, cy=by*bs+bs/2;
            if(cx>=W) cx=W-1; if(cy>=H) cy=H-1;
            RGB c = rm[cy*W+cx];
            mask[by*nx+bx] = (c.r==255 && c.g==0 && c.b==0);
        }
        uint8_t *d_m,*d_c; cudaMalloc(&d_m, nx*ny); cudaMalloc(&d_c, nx*ny);
        cudaMemcpy(d_m, mask.data(), nx*ny, cudaMemcpyHostToDevice);
        dim3 b3(8,8), g3((nx+7)/8,(ny+7)/8);

        cudaEventRecord(start);
        clusterKernel<<<g3,b3>>>(d_m, d_c, nx, ny);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float msC; cudaEventElapsedTime(&msC, start, stop);
        printf("Part C cluster kernel time: %.3f ms\n", msC);

        std::vector<uint8_t> clu(nx*ny);
        cudaMemcpy(clu.data(), d_c, nx*ny, cudaMemcpyDeviceToHost);
        cudaFree(d_m); cudaFree(d_c);

        const int CLTH=4;
        for(int i=0;i<nx*ny;++i) mask[i] = mask[i] && (clu[i]>=CLTH);
        int minBX=nx, minBY=ny, maxBX=-1, maxBY=-1;
        for(int by=0; by<ny; ++by) for(int bx=0; bx<nx; ++bx){
            if(mask[by*nx+bx]){
                minBX=min(minBX,bx);
                minBY=min(minBY,by);
                maxBX=max(maxBX,bx);
                maxBY=max(maxBY,by);
            }
        }
        int minX=minBX*bs, minY=minBY*bs;
        int maxX=min(W-1,(maxBX+1)*bs-1),
            maxY=min(H-1,(maxBY+1)*bs-1);
        std::vector<RGB> out = base;
        if(minBX<=maxBX) drawBox(out, W, H, minX, minY, maxX, maxY);
        writeBMP(argv[2], out, W, H);
    }
    else if(op==4){
        // Part D
        printf("Part D uses CPU embedding, no kernel timing.\n");
        std::vector<uint8_t> rgba;
        int pW,pH;
        if(!readPNG_RGBA(argv[4], rgba, pW, pH)) return 1;
        std::vector<RGB> out = base;
        int offX = atoi(argv[5]), offY = atoi(argv[6]);
        for(int y=0; y<pH; ++y){
            for(int x=0; x<pW; ++x){
                int dx=offX+x, dy=offY+y;
                if(dx<0||dx>=W||dy<0||dy>=H) continue;
                uint8_t a = rgba[4*(y*pW+x)+3];
                if(a>0){
                    out[dy*W+dx].r = rgba[4*(y*pW+x)+0];
                    out[dy*W+dx].g = rgba[4*(y*pW+x)+1];
                    out[dy*W+dx].b = rgba[4*(y*pW+x)+2];
                }
            }
        }
        writeBMP(argv[2], out, W, H);
    }
    else {
        fprintf(stderr,"Unknown op=%d\n",op);
    }

    if(d_img) cudaFree(d_img);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
