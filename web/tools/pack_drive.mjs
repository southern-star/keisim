// Produce a portable file:// demo without a bundler or network requests.
// The tour uses a small graph of static ES modules. Give each one a stable
// bare specifier so its relative imports resolve inside a data URL as well.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = name => fs.readFileSync(path.join(web,name), 'utf8');
const imports = {};
function pack(file) {
  const spec = file==='three' ? file : 'drive/'+file;
  if (imports[spec]) return spec;
  const source=file==='three' ? read('node_modules/three/build/three.module.min.js') :
    read(file).replace(/^(import .*? from )['"]([^'"]+)['"]/gm, (_,prefix,dep) => {
      const name=dep.startsWith('.') ? path.posix.join(path.posix.dirname(file),dep) : dep;
      return prefix+JSON.stringify(pack(name));
    });
  imports[spec]='data:text/javascript;base64,'+Buffer.from(source).toString('base64');
  return spec;
}
const entry=pack('src/drive.js'), towns={};
for(const name of fs.readdirSync(path.join(web,'towns')).sort()){
  if(!/^town_scenic_\w+_v1\.json$/.test(name))continue;
  const data=JSON.parse(read('towns/'+name));
  towns[data.scenic.theme]=data;
}
if(!towns.coast)throw new Error('Export the scenic towns first');
const licenses=['../LICENSE','node_modules/three/LICENSE','vendor/sakuragaoka/LICENSE'].map(f=>read(f)).join('\n');
const html=read('drive.html')
  .replace(/<script type="importmap">.*?<\/script>/,()=>'<script type="importmap">'+JSON.stringify({imports})+'</script>')
  .replace('<script type="module" src="./src/drive.js"></script>',()=>`<script type="application/json" id="towns">${JSON.stringify(towns).replaceAll('<','\\u003c')}</script>
<script type="module">import '${entry}';</script>
<!--${licenses}-->`);
const out=path.resolve(process.argv[2]||'ScenicDrives.html');
fs.writeFileSync(out,html);
console.log(out, Object.keys(towns).length,'roads,',Object.keys(imports).length,'modules');
