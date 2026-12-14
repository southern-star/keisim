// Walk-through only. KeiPilot and the ego renderer own their actors and clock.
import { buildLanes } from '../nav.js';
import { createTraffic } from '../traffic.js';
import { pedSignal } from '../pedestrians.js';

// A station crowd for the walk-through. Cross on the six exported lines, wait
// just behind the kerb and return from the other side on the next walk phase.
// These extra visual actors never enter driving evaluation or training data.
function stationCrowd(ctx, J) {
  const R = ctx.rng('yoimachi-commuters');
  const clothes = [[252,224,173],[206,61,104],[52,124,168],[47,46,69],[236,235,242],
    [71,74,103],[253,131,63],[31,38,70],[22,131,129],[153,103,181]];
  const period = J.green+J.yellow+(J.arrow||0)+J.allred;
  const cycle = period*J.phases;
  const people = [];
  for (const crossing of ctx.town.data.walk.crossings.filter(c => c.junction === J.id)) {
    const [a,b] = crossing.pts;
    const length = Math.hypot(b[0]-a[0],b[1]-a[1]);
    const dx = (b[0]-a[0])/length, dy = (b[1]-a[1])/length;
    for (let i=0; i<(crossing.diagonal ? 16 : 9); i++) {
      const id = 10000+people.length;
      const profile = [R.range(1.48,1.87), ...R.pick(clothes), ...R.pick([[35,34,57],[48,62,87],[109,86,102]]),
        ...R.pick([[235,179,144],[255,212,179],[204,147,112]])];
      const delay = Math.floor(i/4)*1.08 + R.range(.1,1.05);
      const duration = Math.min(length/R.range(1.35,1.8),J.green-delay-.4);
      const lane = (i%4-1.5)*.67 + R.range(-.11,.11);
      const queue = Math.floor(i/4)*.31 + R.range(-.16,.17);
      people.push((t,rows) => {
        const phase = pedSignal(J,crossing.phase,t)[2];
        const reverse = (Math.floor((t+J.offset)/cycle)+i)%2 !== 0;
        const progress = Math.max(0, Math.min(1,(phase-delay)/duration));
        const s = (reverse ? 1-progress : progress)*(length+2*queue)-queue;
        const yaw = Math.atan2(dy,dx) + (reverse !== (progress===1) ? Math.PI : 0);
        const stride = progress === 1 ? 0 : progress * length * 4.25;
        rows.push([id,a[0]+s*dx-lane*dy,a[1]+s*dy+lane*dx,yaw,...profile,stride]);
      });
    }
  }
  return (t,rows) => { for (const person of people) person(t,rows); };
}

export function startNightTraffic(ctx, junction) {
  const T = ctx.town;
  const lanes = buildLanes(T.data);
  const crowd = stationCrowd(ctx,junction);
  const streetLife = promenade(ctx, junction);
  let last, traffic, allCars, allPeople, cx, cy, nextRefresh;
  const counts = ctx.neon.population = {};
  // Only the walk-through owns these pools. Sleeping actors retain their routes,
  // signals still follow world time, and a wide margin keeps handoffs out of view.
  function activate(x,y) {
    const near=(a,b,r)=> (a-x)**2+(b-y)**2 < r*r;
    traffic.cars.length=0; traffic.people.length=0;
    for(const c of allCars) if(near(...c.xy,375)) traffic.cars.push(c);
    for(const p of allPeople) if(near(p.x,p.y,305)) traffic.people.push(p);
    counts.activeCars=traffic.cars.length; counts.activePeople=traffic.people.length;
    cx=x;cy=y; nextRefresh=ctx.time+1;
  }
  ctx.onUpdate((dt,t) => {
    const actors = ctx.services.actors;
    if (!actors) return;
    const x = ctx.camera.position.x+T.origin[0], y = T.origin[1]-ctx.camera.position.z;
    // Pre-roll traffic so the queue at a red signal is already there in a
    // still frame. Seeking a screenshot must also give the same initial state.
    if (last === undefined || t<last || t-last>.25) {
      // reset() alone continues the previous pseudo-random sequence.
      traffic = createTraffic(T.data,lanes,{ count: 860, seed: 17, crossRate: 0 });
      traffic.reset(null);
      allCars=traffic.cars.slice(); allPeople=traffic.people.slice();
      counts.cars=allCars.length; counts.people=allPeople.length;
      activate(x,y);
      last = t-12;
    }
    if(Math.hypot(x-cx,y-cy)>55 || t>=nextRefresh) activate(x,y);
    while (t-last>1e-7) {
      const step = Math.min(.05,t-last);
      traffic.step(step,last,null,null);
      last += step;
    }
    const people = traffic.pedList(x,y,175);
    if (Math.hypot(x-junction.pos[0],y-junction.pos[1])<105) crowd(t,people);
    streetLife(t,people,x,y);
    // The wet mirror has the same horizontal bearing as the main camera.
    const ay=ctx.camera.rotation.y, fx=-Math.sin(ay), fy=Math.cos(ay);
    const visible=(row,range)=>{
      const dx=row[1]-x, dy=row[2]-y, d=Math.hypot(dx,dy);
      return d<range && (Math.abs(ctx.camera.rotation.x)>.6 || dx*fx+dy*fy>-.18*d-6);
    };
    const cars=traffic.drawList(x,y,200).filter(v=>visible(v,200));
    const peds=people.filter(p=>visible(p,165));
    counts.drawnCars=cars.length;counts.drawnPeople=peds.length;
    if(actors.cars.size>170 || actors.peds.size>240) actors.reset();
    actors.update(cars,peds);
    actors.view('main');
  });
}

// Commuters queue on the islands. Shoppers pace both sidewalks between the
// gates, clear of the live lanes and of crossing trajectories.
function promenade(ctx,J) {
  const R=ctx.rng('neon-promenade'), people=[];
  const color=[[253,190,32],[224,216,203],[95,108,152],[24,46,74],[183,37,66],[38,147,158]];
  const profile=()=>[R.range(1.53,1.88),...R.pick(color),35,32,48,255,201,152];
  for(let i=0;i<42;i++){
    const r=ctx.town.roads[32],side=i%2?-1:1,off=R.range(4.13,4.91),start=R.range(0,260);
    const body=profile(), speed=R.range(.89,1.47);
    people.push((t,rows)=>{
      const d=(start+t*speed)%260,sgn=d<130?1:-1;
      const f=r.at(16+Math.min(d,260-d));
      rows.push([12000+i,ctx.town.origin[0]+f.x+f.nx*off*side,ctx.town.origin[1]-f.z-f.nz*off*side,
        Math.atan2(-f.tz*sgn,f.tx*sgn),...body,t*speed*4.25]);
    });
  }
  const west=[];
  for(let i=0;i<35;i++) {
    const r=ctx.town.roads[101], side=i%2?-1:1, offset=R.range(10.6,12.3);
    const start=R.range(0,300), speed=R.range(.84,1.65), body=profile();
    west.push((t,rows)=>{
      const d=(start+t*speed)%300, sgn=d<150?1:-1;
      const f=r.at(14+Math.min(d,300-d));
      rows.push([12300+i,ctx.town.origin[0]+f.x+f.nx*offset*side,ctx.town.origin[1]-f.z-f.nz*offset*side,
        Math.atan2(-f.tz*sgn,f.tx*sgn),...body,t*speed*4.25]);
    });
  }
  const guests=(ctx.neon.guests||[]).map(({x,z,yaw},i)=>
    [12200+i,ctx.town.origin[0]+x,ctx.town.origin[1]-z,yaw,...profile(),0]);
  const queue=[];
  for(let i=0;i<23;i++) {
    const x=J.pos[0]-112+i%4*14+R.range(1.29,1.66),y=J.pos[1]-63-Math.floor(i/4)*1.84-R()*.41;
    queue.push([12100+i,x,y,-.7,...profile(),0]);
  }
  return (t,rows,x,y)=>{
    if(Math.hypot(x-J.pos[0]-100,y-J.pos[1]-92)<249) for(const add of people) add(t,rows);
    if(Math.hypot(x-J.pos[0]+90,y-J.pos[1]+63)<205) rows.push(...queue);
    if(Math.hypot(x-J.pos[0]-100,y-J.pos[1]+85)<235) rows.push(...guests);
    if(Math.hypot(x-J.pos[0]+445,y-J.pos[1]-4)<255) for(const add of west) add(t,rows);
  };
}
