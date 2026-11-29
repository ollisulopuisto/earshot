import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
const source = readFileSync(new URL('../src/earshot/listen.py', import.meta.url), 'utf8');
const end = source.indexOf('</script>');
const registryStart = source.indexOf('const LISTEN_SHORTCUTS');
const start = registryStart >= 0 ? registryStart : source.indexOf('document.addEventListener("keydown"');
let handler, plays = 0, selected = [], seeks = [];
const view = {toggle:()=>plays++, visibleOrder:()=>[2,0,1], select:i=>selected.push(i), position:()=>10, seek:t=>seeks.push(t)};
const doc = {activeElement:null, querySelectorAll:()=>[], addEventListener:(_,fn)=>{handler=fn;}};
const sandbox = {document:doc,state:{active:null},views:[view]};
vm.runInNewContext(source.slice(start,end) + '\n;globalThis.__rows = LISTEN_SHORTCUTS;', sandbox);
const event = (key, code=key, extra={}) => ({key,code,target:{},preventDefault(){this.defaultPrevented=true;},...extra});
handler(event(' ','Space',{altKey:true}));
assert.equal(plays,0,'Option-Space must not play');
handler(event(' ','Space')); assert.equal(plays,1);
handler(event('1')); assert.deepEqual(selected,[2]);
handler(event('ArrowLeft'));handler(event('ArrowRight'));assert.deepEqual(seeks,[8,12]);
for(const [key,code] of [[' ','Space'],['2','Digit2'],['ArrowLeft','ArrowLeft'],['ArrowRight','ArrowRight']]) {
 for(const extra of [{metaKey:true},{ctrlKey:true},{altKey:true},{shiftKey:true},{isComposing:true},{keyCode:229},{defaultPrevented:true},{target:{isContentEditable:true}},{target:{closest:()=>({})}},{composedPath:()=>[{isContentEditable:true}]}]) {
  const before=[plays,selected.length,seeks.length];handler(event(key,code,extra));assert.deepEqual([plays,selected.length,seeks.length],before);
 }
}
doc.activeElement={isContentEditable:true};handler(event(' ','Space'));assert.equal(plays,1);
doc.activeElement=null;doc.querySelectorAll=()=>[{getClientRects:()=>[{}]}];handler(event(' ','Space'));assert.equal(plays,1);
doc.querySelectorAll=()=>[];handler(event('9'));assert.deepEqual(selected,[2]);
const bar = {closest:()=>null};
view.el = {contains:el=>el===bar};
doc.activeElement=bar;
handler(event('ArrowRight','ArrowRight',{target:bar}));assert.equal(seeks.at(-1),12);
const button={closest:selector=>selector.includes('button')?{}:null};
doc.activeElement=button;
const count=plays;handler(event(' ','Space',{target:button}));assert.equal(plays,count);
handler(event('ArrowLeft','ArrowLeft',{target:button}));assert.equal(seeks.at(-1),8);
handler(event('2','Digit2',{target:button}));assert.equal(selected.at(-1),0);
// Registry dispatch contract: every registered command must run a handler.
// A row without a dispatch branch is a dead key (the Kuulas Shift+End bug class).
{
  const playsBefore = plays, selectedBefore = selected.length, seeksBefore = seeks.length;
  doc.activeElement = null;
  doc.querySelectorAll = () => [];
  const wideView = {toggle:()=>plays++, visibleOrder:()=>[...Array(9).keys()], select:i=>selected.push(i), position:()=>10, seek:t=>seeks.push(t)};
  wideView.el = view.el;
  sandbox.views = [wideView];
  for (const row of sandbox.__rows) {
    const before = [plays, selected.length, seeks.length];
    handler({key: row.key ?? ' ', code: row.code ?? row.key, target: {}, preventDefault(){this.defaultPrevented=true;}});
    assert.notDeepEqual([plays, selected.length, seeks.length], before,
      `registered command "${row.id}" (${row.code ?? row.key}) ran no handler`);
  }
  assert.deepEqual([plays, selected.length, seeks.length], [playsBefore + 1, selectedBefore + 9, seeksBefore + 2]);
  sandbox.views = [view];
}
console.log('actual listening handler: bare keys, modifiers, editing, controls, dialog, IME, bounds pass');
