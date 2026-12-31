// The boxes of many.ent, laid out by Clay 0.14 (commit e6cc36941a).
//
//   clang -O3 -march=native -DCOLS=12 -DROWS=20 -DFRAMES=1000 -DENDARG=0.016f -I. clay.c -lm
#define CLAY_IMPLEMENTATION
#include "clay.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec/1e3;}
static void err(Clay_ErrorData e){fprintf(stderr,"clay: %.*s\n",(int)e.errorText.length,e.errorText.chars);}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
int main(void){
  int n=COLS*ROWS+COLS+1; Clay_SetMaxElementCount(n+64); 
  uint32_t m=Clay_MinMemorySize(); void*p=malloc(m);
  Clay_Initialize(Clay_CreateArenaWithCapacityAndMemory(m,p),(Clay_Dimensions){4000,4000},(Clay_ErrorHandler){err,0});
  float picked=10; static double t[2000]; double sum=0; int cmds=0;
  for(int f=0;f<FRAMES+20;f++){ picked+=1; double a=now();
    Clay_BeginLayout();
    CLAY_AUTO_ID({.layout={.sizing={CLAY_SIZING_FIXED(4000),CLAY_SIZING_FIXED(4000)},.padding={2,2,2,2},.childGap=1},.backgroundColor={1,1,1,255}}){
      for(int i=0;i<COLS;i++) CLAY_AUTO_ID({.layout={.sizing={CLAY_SIZING_FIXED(12),CLAY_SIZING_FIT(0)},.padding={1,1,1,1},.childGap=1,.layoutDirection=CLAY_TOP_TO_BOTTOM},.backgroundColor={2,2,2,255}}){
        for(int j=0;j<ROWS;j++) CLAY_AUTO_ID({.layout={.sizing={CLAY_SIZING_FIXED(10),CLAY_SIZING_FIXED(i==COLS/2&&j==ROWS/2?picked:10)}},.backgroundColor={3,3,3,255}}){}
      }}
    Clay_RenderCommandArray r=Clay_EndLayout(ENDARG);
    double b=now(); cmds=r.length; sum+=r.internalArray[r.length-1].boundingBox.y; if(f>=20)t[f-20]=b-a; }
  qsort(t,FRAMES,sizeof(double),cmp);
  printf("clay %d boxes: median %.1f us, commands %d, arena %.1f MB, sum %.0f\n",n,t[FRAMES/2],cmds,m/1e6,sum);
}
