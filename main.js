
import * as tf from '@tensorflow/tfjs';
import * as posedetection from '@tensorflow-models/pose-detection';

const fileEl   = document.getElementById('file');
const startBtn = document.getElementById('startBtn');
const statusEl = document.getElementById('status');
const errorEl  = document.getElementById('error');
const videoEl  = document.getElementById('video');
const canvas   = document.getElementById('canvas');
const ctx      = canvas.getContext('2d');

const logEl    = document.getElementById('log');
const historyEl = document.getElementById('history');
let historyArr = [];
let historyTimeArr = [];
let groundR = null, groundL = null;

let detector=null, running=false;

function setStatus(t){ statusEl.textContent=t; }
function log(t){
  logEl.textContent = t;
  const time = Math.floor(videoEl.currentTime);
  historyArr.push(t);
  historyTimeArr.push(time);
  // 履歴は全フレーム分保持
  renderHistory();
}

function renderHistory(){
  const now = Math.floor(videoEl.currentTime);
  historyEl.innerHTML = historyArr.map((h,i) => {
    const t = historyTimeArr[i];
    const highlight = (t === now) ? 'background:#ffe066;font-weight:bold;' : '';
    return `<div style="${highlight}">${t}s: ${h}</div>`;
  }).join('');
}

// 動画の再生位置が変わったら履歴ハイライトを更新
videoEl.addEventListener('timeupdate', renderHistory);
function sleep(ms){ return new Promise(r=>setTimeout(r,ms)); }

// 初期化：WebGL→ダメならWASMに自動フォールバック
async function initDetector(){
  try{
    setStatus('WebGL初期化…');
    await tf.setBackend('webgl'); await tf.ready();
    setStatus('モデル読込中（WebGL）…');
  }catch(e){
    setStatus('WebGL不可→WASM切替…');
    await tf.setBackend('wasm'); await tf.ready();
    setStatus('モデル読込中（WASM）…');
  }
  try {
    detector = await posedetection.createDetector(
      posedetection.SupportedModels.MoveNet,
      { modelType: posedetection.movenet.modelType.MULTIPOSE_LIGHTNING }
    );
    setStatus('準備完了：動画を選び、再生→「解析開始」');
  } catch(e) {
    setStatus('モデルの読み込みに失敗しました');
    errorEl.textContent = 'モデルの読み込みに失敗しました。';
    console.error('Detector初期化エラー:', e);
  }
}
initDetector().catch(e=>{
  setStatus('初期化失敗');
  errorEl.textContent='モデルの初期化に失敗しました。';
  console.error('Detector初期化エラー:', e);
});

// 動画選択
fileEl.addEventListener('change',()=>{
  const f=fileEl.files[0]; if(!f) return;
  videoEl.src=URL.createObjectURL(f);
  startBtn.disabled=true;
  setStatus('動画の準備中…');
  log('');
  errorEl.textContent='';
  videoEl.onloadedmetadata = () => {
    startBtn.disabled=false;
    setStatus('動画を再生してから「解析開始」を押してください');
  };
});

// 解析開始
startBtn.addEventListener('click', async ()=>{
  if(!detector) {
    errorEl.textContent = 'モデルが初期化されていません';
    return;
  }
  if(videoEl.readyState < 2) {
    errorEl.textContent = '動画のメタデータが取得できていません';
    return;
  }
  try{ await videoEl.play(); }catch{}
  running=true; startBtn.disabled=true;
  setStatus('解析中…（停止は動画の一時停止）');
  // 最初のフレームで地面位置記録
  groundR = null; groundL = null;
  analyzeLoop();
});

// 解析ループ（12fps）
async function analyzeLoop(){
  const fps=12, interval=1000/fps;
  while(running && !videoEl.ended){
    if(videoEl.paused){ running=false; break; }
    try{
      const poses = await detector.estimatePoses(videoEl,{flipHorizontal:false});
      draw(poses);
      summary(poses);
    }catch(e){
      errorEl.textContent='解析エラー: '+e;
      running=false; break;
    }
    await sleep(interval);
  }
  setStatus(videoEl.ended?'完了':'一時停止中');
  startBtn.disabled=false;
}

// 描画
function draw(poses){
  const vw=videoEl.videoWidth, vh=videoEl.videoHeight;
  if(!vw || !vh) return;
  canvas.width=640; canvas.height=Math.round(640*vh/vw);
  ctx.drawImage(videoEl,0,0,canvas.width,canvas.height);
  ctx.fillStyle='#00FF88';
  for(const p of poses.slice(0,3)){
    for(const k of p.keypoints){
      if(k.score>0.5){
        const x=k.x*canvas.width/vw, y=k.y*canvas.height/vh;
        ctx.fillRect(x-2,y-2,4,4);
      }
    }
  }
}

// サマリ（手が鼻より上か）
function summary(poses){
  if(!poses.length){ log('検出: 0人'); return; }
  const p=poses[0], by=n=>p.keypoints.find(k=>k.name===n);
  // 上半身
  const nose=by('nose'), rw=by('right_wrist'), lw=by('left_wrist');
  const re=by('right_elbow'), le=by('left_elbow');
  const rs=by('right_shoulder'), ls=by('left_shoulder');
  // 下半身
  const rhip=by('right_hip'), lhip=by('left_hip');
  const rknee=by('right_knee'), lknee=by('left_knee');
  const rankle=by('right_ankle'), lankle=by('left_ankle');
  if(!nose||!rw||!lw||!re||!le||!rs||!ls||!rhip||!lhip||!rknee||!lknee||!rankle||!lankle){ log(`検出:${poses.length}人（部位不足）`); return; }
  // 地面位置記録（最初のフレームのみ）
  if(groundR === null) groundR = rankle.y;
  if(groundL === null) groundL = lankle.y;
  // 手の上下
  const upR=rw.y<nose.y, upL=lw.y<nose.y;
  // 手の回転（肘より手首が前なら「前」、後ろなら「後」）
  const rotR = rw.x > re.x ? '前' : '後';
  const rotL = lw.x < le.x ? '前' : '後';
  // 肘の曲がり角度（肩-肘-手首の角度）
  function angle(ax,ay,bx,by,cx,cy){
    // 3点(b:頂点)の角度
    const abx=ax-bx, aby=ay-by, cbx=cx-bx, cby=cy-by;
    const dot=abx*cbx+aby*cby;
    const normA=Math.sqrt(abx*abx+aby*aby), normC=Math.sqrt(cbx*cbx+cby*cby);
    const cos=dot/(normA*normC);
    return Math.round(Math.acos(cos)*180/Math.PI);
  }
  const angleR = angle(rs.x,rs.y,re.x,re.y,rw.x,rw.y);
  const angleL = angle(ls.x,ls.y,le.x,le.y,lw.x,lw.y);
  // 膝の曲がり角度（股-膝-足首の角度）
  const angleKR = angle(rhip.x,rhip.y,rknee.x,rknee.y,rankle.x,rankle.y);
  const angleKL = angle(lhip.x,lhip.y,lknee.x,lknee.y,lankle.x,lankle.y);
  // 足の高さ（地面より上なら↑）
  const upFootR = rankle.y < groundR - 5 ? '↑' : '-';
  const upFootL = lankle.y < groundL - 5 ? '↑' : '-';
  // 開脚度（股関節間の距離）
  const hipDist = Math.round(Math.abs(rhip.x - lhip.x));
  log(
    `人数:${poses.length} / 手：右${upR?'↑':'-'}(${rotR}) 左${upL?'↑':'-'}(${rotL})（↑＝上、-＝下, 前/後=回転）\n`+
    `肘角度: 右${angleR}° 左${angleL}°\n`+
    `膝角度: 右${angleKR}° 左${angleKL}°\n`+
    `足: 右${upFootR} 左${upFootL}（↑＝地面より上）\n`+
    `開脚度: ${hipDist}`
  );
}
