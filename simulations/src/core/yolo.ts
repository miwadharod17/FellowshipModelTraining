export type Box = { id: string; x: number; y: number; w: number; h: number; score: number; className: string; color: string };
export function intersectionOverUnion(a: Pick<Box,"x"|"y"|"w"|"h">, b: Pick<Box,"x"|"y"|"w"|"h">): number {
  const left=Math.max(a.x,b.x), top=Math.max(a.y,b.y);
  const right=Math.min(a.x+a.w,b.x+b.w), bottom=Math.min(a.y+a.h,b.y+b.h);
  const intersection=Math.max(0,right-left)*Math.max(0,bottom-top);
  const union=a.w*a.h+b.w*b.h-intersection;
  return union>0?intersection/union:0;
}
export function confidenceFilter(boxes:Box[],threshold:number){return boxes.filter(b=>b.score>=threshold);}
export function nonMaximumSuppression(boxes:Box[],iouThreshold:number):Box[]{
  const byClass=new Map<string,Box[]>();
  for(const box of boxes){const list=byClass.get(box.className)??[];list.push(box);byClass.set(box.className,list);}
  const kept:Box[]=[];
  for(const group of byClass.values()){
    const pending=[...group].sort((a,b)=>b.score-a.score);
    while(pending.length){const best=pending.shift()!;kept.push(best);
      for(let i=pending.length-1;i>=0;i--) if(intersectionOverUnion(best,pending[i])>iouThreshold) pending.splice(i,1);
    }
  }
  return kept.sort((a,b)=>b.score-a.score);
}
export const SAMPLE_BOXES:Box[]=[
 {id:"b1",x:12,y:22,w:25,h:53,score:.94,className:"person",color:"#35d6b2"},
 {id:"b2",x:14,y:24,w:24,h:51,score:.78,className:"person",color:"#35d6b2"},
 {id:"b3",x:52,y:35,w:31,h:35,score:.88,className:"car",color:"#f4bd5c"},
 {id:"b4",x:54,y:37,w:29,h:33,score:.63,className:"car",color:"#f4bd5c"},
 {id:"b5",x:77,y:18,w:13,h:24,score:.57,className:"traffic light",color:"#a78bfa"},
 {id:"b6",x:4,y:60,w:18,h:25,score:.32,className:"dog",color:"#60a5fa"},
];
