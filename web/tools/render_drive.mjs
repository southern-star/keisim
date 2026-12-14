// Render stills or a JPEG stream from the offline tour. The same headless
// Chromium setup as shot.mjs. No screen capture or realtime timing required.
// node tools/render_drive.mjs /path/to/ScenicDrives.html [--movie] [--width=1280]
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {once} from 'node:events';
import puppeteer from 'puppeteer-core';

const survey=process.argv.includes('--survey');
const shots=survey ? [12,62,122,170,245,310,394,445,570,781,970,1182].map(s=>['coast',0,s,1]) : [
  ['coast',0,18,5],['coast',2,325,4],['forest',1,120,4],['alpine',0,50,5],
  ['desert',3,300,4],['lake',0,68,4],['sunset',0,24,5],
];
const movie=process.argv.includes('--movie');
const width=Number(process.argv.find(x=>x.startsWith('--width='))?.split('=')[1]||1280);
const height=2*Math.round(width*9/32), fps=24;
const file=pathToFileURL(path.resolve(process.argv[2]));
file.search='shot=1';
const executablePath=process.env.CHROME || ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome','/usr/bin/chromium','C:/Program Files/Google/Chrome/Application/chrome.exe'].find(p=>fs.existsSync(p));
if(!executablePath)throw Error('Set CHROME to your Chromium executable');
if(!movie) fs.mkdirSync('shots',{recursive:true});
const browser=await puppeteer.launch({executablePath,headless:true,defaultViewport:{width,height,deviceScaleFactor:1},
  args:['--enable-gpu','--enable-webgl','--disable-extensions','--no-first-run']});
try {
  const page=await browser.newPage();
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,1400));});
  await page.goto(file.href,{waitUntil:'load'});
  if(errors.length)throw Error(errors.join('\n'));
  await page.waitForFunction(()=>window.__driveFrame,{timeout:12000});
  if(!movie) await page.screenshot({path:'shots/tour.png'});
  for(const [theme,view,start,duration] of shots) {
    console.error(theme,view,start);
    for(let i=0;i<(movie?duration*fps:1);i++){
      const jpeg=await page.evaluate((...args)=>window.__driveFrame(...args),theme,view,start,i/fps,movie);
      if(errors.length)throw Error(errors.join('\n'));
      const frame=Buffer.from(jpeg.split(',')[1],'base64');
      if(!movie)fs.writeFileSync('shots/'+theme+(survey?start:view)+'.jpg',frame);
      else if(!process.stdout.write(frame))await once(process.stdout,'drain');
    }
  }
} finally {
  await browser.close();
}
