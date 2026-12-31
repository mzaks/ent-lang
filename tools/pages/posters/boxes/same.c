// The window of pane.ent, laid out by Clay at 602 sizes: prints where each box
// comes (cards beside or below one another, width, box, x, y, w, h).
#define CLAY_IMPLEMENTATION
#include "clay.h"
#include <stdio.h>
#include <stdlib.h>
static void err(Clay_ErrorData e){fprintf(stderr,"clay: %.*s\n",(int)e.errorText.length,e.errorText.chars);}
#define G CLAY_SIZING_GROW(0)
#define F(x) CLAY_SIZING_FIXED(x)
#define BG(n) .backgroundColor={n,n,n,255}
int main(void){ uint32_t m=Clay_MinMemorySize();
 Clay_Initialize(Clay_CreateArenaWithCapacityAndMemory(m,malloc(m)),(Clay_Dimensions){2000,2000},(Clay_ErrorHandler){err,0});
 for(int below=0;below<2;below++) for(int w=640;w>=340;w-=1){
  Clay_BeginLayout();
  CLAY_AUTO_ID({.layout={.sizing={F(w),F(300)},.padding={8,8,8,8},.childGap=8},BG(1)}){
   CLAY_AUTO_ID({.layout={.sizing={F(120),G},.padding={6,6,6,6},.childGap=5,.layoutDirection=CLAY_TOP_TO_BOTTOM},BG(2)}){ for(int i=0;i<5;i++)CLAY_AUTO_ID({.layout={.sizing={G,F(26)}},BG(10+i)}){} }
   CLAY_AUTO_ID({.layout={.sizing={G,G},.childGap=8,.layoutDirection=CLAY_TOP_TO_BOTTOM},BG(3)}){
    CLAY_AUTO_ID({.layout={.sizing={G,F(44)},.padding={8,8,8,8},.childGap=8,.childAlignment={CLAY_ALIGN_X_RIGHT,CLAY_ALIGN_Y_CENTER}},BG(4)}){
     CLAY_AUTO_ID({.layout={.sizing={F(46),F(26)}},BG(5)}){} CLAY_AUTO_ID({.layout={.sizing={F(68),F(26)}},BG(6)}){} }
    CLAY_AUTO_ID({.layout={.sizing={G,G},.childGap=8,.layoutDirection=below?CLAY_TOP_TO_BOTTOM:CLAY_LEFT_TO_RIGHT},BG(7)}){
     for(int i=0;i<3;i++) CLAY_AUTO_ID({.layout={.sizing={i==1?CLAY_SIZING_GROW(0,120):CLAY_SIZING_GROW(0),G},.padding={8,8,8,8},.layoutDirection=CLAY_TOP_TO_BOTTOM,.childAlignment={CLAY_ALIGN_X_LEFT,CLAY_ALIGN_Y_BOTTOM}},BG(20+i)}){ CLAY_AUTO_ID({.layout={.sizing={CLAY_SIZING_PERCENT(0.5),F(8)}},BG(30+i)}){} } }
    CLAY_AUTO_ID({.layout={.sizing={G,F(26)},.padding={6,6,6,6}},BG(8)}){}
   }}
  Clay_RenderCommandArray r=Clay_EndLayout(0.016f);
  for(int i=0;i<r.length;i++){Clay_RenderCommand*c=&r.internalArray[i];printf("%d %d %d %.3f %.3f %.3f %.3f\n",below,w,(int)c->renderData.rectangle.backgroundColor.r,c->boundingBox.x,c->boundingBox.y,c->boundingBox.width,c->boundingBox.height);}
 }}
