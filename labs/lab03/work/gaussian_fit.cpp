// [INPUT] 以世界坐标记录的中心、RGB、不透明度和三根高斯轴，以及相机内外参。
// [OUTPUT] 返回前向合成颜色，训练时还返回 Charbonnier 损失与逐点梯度。
// [POS] 供 fit_scene.py 使用的 CPU 可微渲染器，深度次序在单次求导中固定。
// [PROTOCOL]: Update this header on change, then check CLAUDE.md
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstddef>
struct Disc {
    int id,x0,x1,y0,y1;
    double z,px,py,aa,bb,cc,ax[3],ay[3],lz[3];
};
static double dot(const double* a,const double* b){
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
extern "C" double trace_gaussians(int h,int w,int n, const double *camera, const double *g,
                                  double blur,double *image,const double *truth,double *grad,double *coverage){
    const double fx=camera[12],fy=camera[13],cx=camera[14],cy=camera[15];
    const bool train=truth!=nullptr;
    std::vector<Disc> list;
    list.reserve(n);
    // 协方差为 L L^T。直接投影三个列向量以避免形成中间矩阵。
    for(int i=0;i<n;i++){
        const double *p=g+16*i;
        Disc d;
        d.z=dot(camera+6,p)+camera[11];
        if(d.z<=.2||p[6]<=0)continue;
        const double x=(dot(camera,p)+camera[9])/d.z,y=(dot(camera+3,p)+camera[10])/d.z;
        d.px=fx*x+cx;d.py=fy*y+cy;
        for(int k=0;k<3;k++){
            const double *u=p+7+3*k;
            d.lz[k]=dot(camera+6,u);
            d.ax[k]=(dot(camera,u)-x*d.lz[k])*fx/d.z;
            d.ay[k]=(dot(camera+3,u)-y*d.lz[k])*fy/d.z;
        }
        const double a=dot(d.ax,d.ax)+blur,c=dot(d.ay,d.ay)+blur,b=dot(d.ax,d.ay);
        const double det=a*c-b*b;
        if(det<=1e-14)continue;
        const double rx=std::sqrt(16*a),ry=std::sqrt(16*c);
        d.x0=std::max(0,int(std::ceil(d.px-rx-.5)));
        d.x1=std::min(w-1,int(std::floor(d.px+rx-.5)));
        d.y0=std::max(0,int(std::ceil(d.py-ry-.5)));
        d.y1=std::min(h-1,int(std::floor(d.py+ry-.5)));
        if(d.x0>d.x1||d.y0>d.y1)continue;
        d.id=i; d.aa=c/det;d.bb=-b/det;d.cc=a/det;
        list.push_back(d);
    }
    std::sort(list.begin(),list.end(),[](const Disc& a,const Disc& b){
        return a.z==b.z?a.id<b.id:a.z<b.z;});
    const int count=h*w;
    std::vector<double> T(count),prefix(train?count*3:0),dl(train?count*3:0);
    double loss=0;
    for(int pass=0;pass<=int(train);pass++){
        std::fill(T.begin(),T.end(),1.);
        double *buf=pass?prefix.data():image;
        std::fill(buf,buf+3*count,0.);
        for(const auto &d:list){
            const double *p=g+16*d.id;
            double du=0,dv=0,da=0,db=0,dc=0;
            double *out=pass?grad+16*d.id:nullptr;
            for(int y=d.y0;y<=d.y1;y++){
                const double dy=y+.5-d.py;
                for(int x=d.x0;x<=d.x1;x++){
                    const int j=y*w+x;
                    if(T[j]<1e-6)continue;
                    const double dx=x+.5-d.px;
                    const double mx=d.aa*dx+d.bb*dy,my=d.bb*dx+d.cc*dy;
                    const double r=mx*dx+my*dy;
                    if(r>16.)continue;
                    const double f=std::exp(-.5*r),alpha=f*p[6],wt=T[j]*alpha;
                    double *A=buf+3*j;
                    if(pass){
                        double dAlpha=0;
                        for(int k=0;k<3;k++){
                            const double l=dl[3*j+k];
                            out[3+k]+=l*wt;
                            dAlpha+=l*(T[j]*p[3+k]+A[k]-image[3*j+k]);
                        }
                        dAlpha/=1-alpha;
                        out[6]+=dAlpha*f;
                        const double e=dAlpha*alpha;
                        du+=e*mx; dv+=e*my;
                        da+=e*mx*mx; db+=e*mx*my; dc+=e*my*my;
                    }
                    for(int k=0;k<3;k++)A[k]+=wt*p[3+k];
                    T[j]*=1.-alpha;
                }
            }
            if(!pass)continue;
            const double x=(d.px-cx)/fx,y=(d.py-cy)/fy;
            double dz=0;
            for(int k=0;k<3;k++){
                const double ax=da*d.ax[k]+db*d.ay[k],ay=db*d.ax[k]+dc*d.ay[k];
                const double u=ax*fx/d.z,v=ay*fy/d.z;
                for(int c=0;c<3;c++)out[7+3*k+c]+=u*camera[c]+v*camera[3+c]-(x*u+y*v)*camera[6+c];
                dz-=ax*d.ax[k]+ay*d.ay[k];
                du-=ax*d.lz[k]/d.z;dv-=ay*d.lz[k]/d.z;
            }
            for(int c=0;c<3;c++)out[c]+=(fx*du*camera[c]+fy*dv*camera[3+c]+(dz-fx*du*x-fy*dv*y)*camera[6+c])/d.z;
        }
        if(!pass){
            for(int i=0;i<3*count;i++){
                image[i]+=.5*T[i/3];
                if(train){
                    double e=image[i]-truth[i];
                    double r=std::sqrt(e*e+.02*.02);
                    dl[i]=e/r;
                    loss+=r-.02;
                }
            }
        }
    }
    if(coverage)for(int j=0;j<count;j++)coverage[j]=1.-T[j];
    return loss;
}
