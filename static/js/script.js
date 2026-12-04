/**
 * script.js - Squat Depth Check
 * 모드 전환, 브라우저 카메라 프레임 전송, 화면 갱신
 */

// ============================================================================
// 1. 상태
// ============================================================================

const state = {
    angle: 0,
    depth: 'READY',
    repCount: 0,
    repTarget: 100,
    counterState: 'IDLE',
    guidance: '',
    cameraError: '',    // 카메라를 켜지 못한 이유
    bib: '',
    link: 'OFF',        // 서버 연결: OFF, LIVE, DISCONNECTED
    official: false,    // 판정 기준: false 연습, true 대회
    keypoints: [],
    side: null,
    hipHeight: null,
    facing: null,
    leftKnee: 0,
    rightKnee: 0,
    showKeypoints: true,
    isPaused: false,
    cameraRun: 0,       // 카메라를 켤 때마다 증가: 이전 전송 루프를 끝내는 용도
    cameraOn: false,
    starting: false,
    unbroken: false,    // 심판이 UNBROKEN 달성을 선언
    unbrokenUnseen: false, // 선수 화면에서 아직 팝업을 못 봄
    judgeCalled: false, // 헤드 저지 호출 표시
    celebratedAt: 0,    // 목표 달성 배너를 이미 띄운 횟수
    timerOn: false,     // 시간 측정 옵션
    timerStartedAt: null, // 측정 중이면 시작 시각, 멈춰 있으면 null
    timerElapsed: 0,    // 멈추기 전까지 쌓인 시간(ms)
};

const $ = (id) => document.getElementById(id);
const all = (selector) => document.querySelectorAll(selector);

// ============================================================================
// 2. API
// ============================================================================

const SEND_WIDTH = 640;          // 서버로 보내는 프레임의 긴 변 길이
const MIN_FRAME_INTERVAL = 33;   // 최대 약 30fps
const ERROR_RETRY_DELAY = 1000;

/** 탭마다 고유한 ID: 서버가 접속자별로 횟수를 따로 센다 */
function getSessionId() {
    let id = sessionStorage.getItem('absc-session');
    if (!id) {
        const bytes = crypto.getRandomValues(new Uint8Array(16));
        id = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
        sessionStorage.setItem('absc-session', id);
    }
    return id;
}

const SESSION_ID = getSessionId();

function api(path, options = {}) {
    return fetch(path, {
        ...options,
        headers: { 'X-Session-Id': SESSION_ID, ...(options.headers || {}) },
    });
}

/** POST 후 성공하면 응답 JSON, 실패하면 null */
async function post(path, body) {
    try {
        const response = await api(path, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: body ? JSON.stringify(body) : undefined,
        });
        if (!response.ok) throw new Error(`API 에러 ${response.status}`);
        return await response.json();
    } catch (error) {
        console.error(`${path} 실패:`, error);
        setLink('DISCONNECTED');
        return null;
    }
}

function applyData(data) {
    state.angle = data.knee_angle || 0;
    state.depth = data.depth_state || 'UNKNOWN';
    state.repCount = data.rep_count || 0;
    state.repTarget = data.rep_target || 100;
    state.counterState = data.counter_state || 'IDLE';
    state.guidance = data.guidance || '';
    state.bib = data.athlete_name || '';
    state.official = Boolean(data.official);
    state.keypoints = data.keypoints || [];
    state.hipHeight = data.knee_angle ? data.hip_height : null;
    state.facing = data.shoulder_ratio;
    state.leftKnee = data.left_knee || 0;
    state.rightKnee = data.right_knee || 0;
    state.side = data.knee_angle ? data.side : null;  // 다리를 놓치면 표시도 숨김
    render();
}

// ============================================================================
// 3. 카메라
// ============================================================================

const sendCanvas = document.createElement('canvas');

function showCameraError(message) {
    state.cameraError = message;
    render();
}

async function startCamera() {
    if (state.cameraOn || state.starting) return;
    const video = $('video-feed');

    if (!navigator.mediaDevices?.getUserMedia) {
        showCameraError('이 주소에서는 카메라를 쓸 수 없습니다 (HTTPS 또는 localhost 필요)');
        return;
    }

    state.starting = true;
    $('start-btn').disabled = true;
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
            audio: false,
        });
        if ($('board').hidden) {  // 권한을 기다리는 동안 시작 화면으로 돌아간 경우
            stream.getTracks().forEach((track) => track.stop());
            return;
        }
        video.srcObject = stream;
        await video.play();
    } catch (error) {
        console.error('카메라 시작 실패:', error);
        showCameraError(error.name === 'NotAllowedError'
            ? '카메라 권한을 허용해 주세요'
            : '카메라를 시작할 수 없습니다');
        return;
    } finally {
        state.starting = false;
        $('start-btn').disabled = false;
    }

    state.cameraOn = true;
    state.cameraRun += 1;
    state.guidance = '';
    state.cameraError = '';
    $('start-btn').hidden = true;
    render();
    frameLoop(state.cameraRun);
    animatePose(state.cameraRun);
}

function stopCamera() {
    const video = $('video-feed');
    video.srcObject?.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
    Object.assign(state, {
        cameraOn: false, cameraError: '', isPaused: false, angle: 0, depth: 'READY',
        counterState: 'IDLE', guidance: '', keypoints: [], side: null, hipHeight: null, facing: null, leftKnee: 0, rightKnee: 0,
    });
    state.cameraRun += 1;
    $('start-btn').hidden = false;
    $('pause-overlay').hidden = true;
    $('pause-btn').textContent = '⏸ PAUSE';
    setLink('OFF');
    drawPose();
    render();
}

function captureFrame(video) {
    const scale = Math.min(1, SEND_WIDTH / Math.max(video.videoWidth, video.videoHeight));
    sendCanvas.width = Math.round(video.videoWidth * scale);
    sendCanvas.height = Math.round(video.videoHeight * scale);
    sendCanvas.getContext('2d').drawImage(video, 0, 0, sendCanvas.width, sendCanvas.height);
    return new Promise((resolve) => sendCanvas.toBlob(resolve, 'image/jpeg', 0.7));
}

/** 한 번에 한 프레임만 보낸다: 서버가 느리면 전송 속도도 따라 느려진다 */
async function frameLoop(run) {
    if (run !== state.cameraRun) return;
    const video = $('video-feed');
    const started = performance.now();
    let delay = MIN_FRAME_INTERVAL;

    try {
        if (!state.isPaused && !document.hidden && video.videoWidth) {
            const response = await api('/api/frame', {
                method: 'POST',
                headers: { 'Content-Type': 'image/jpeg' },
                body: await captureFrame(video),
            });
            if (!response.ok) throw new Error(`API 에러 ${response.status}`);

            const data = await response.json();
            if (run === state.cameraRun && !state.isPaused) {
                applyData(data);
                setLink('LIVE');
            }
            delay = Math.max(0, MIN_FRAME_INTERVAL - (performance.now() - started));
        }
    } catch (error) {
        console.error('프레임 전송 실패:', error);
        if (run === state.cameraRun) setLink('DISCONNECTED');
        delay = ERROR_RETRY_DELAY;
    }

    setTimeout(() => frameLoop(run), delay);
}

// ============================================================================
// 4. 그리기
// ============================================================================

// 스쿼트 판정에 필요한 몸통과 다리만 그린다 (얼굴, 팔은 생략). COCO 인덱스
const SIDES = {
    left: { shoulder: 5, hip: 11, knee: 13, ankle: 15 },
    right: { shoulder: 6, hip: 12, knee: 14, ankle: 16 },
};
const FOLLOW_MS = 60;  // 새 좌표를 따라가는 시간: 프레임 사이를 부드럽게 이어 줌

let shownPoints = [];  // 화면에 그려진 좌표 (목표 좌표를 향해 조금씩 이동)
let lastDraw = 0;

function drawPose(now = performance.now()) {
    const canvas = $('pose-overlay');
    const video = $('video-feed');
    // 영상 원본 크기로 그려야 선이 선명함. 좌표는 전송한 프레임 기준이라 배율 적용
    const width = video.videoWidth || sendCanvas.width;
    const height = video.videoHeight || sendCanvas.height;
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);

    const follow = Math.min(1, (now - lastDraw) / FOLLOW_MS);
    lastDraw = now;
    const ratio = width / sendCanvas.width;
    shownPoints = state.keypoints.map(([x, y, confidence], i) => {
        const target = { x: x * ratio, y: y * ratio, visible: confidence >= 0.5 };
        const old = shownPoints[i];
        if (!old?.visible || !target.visible) return target;
        return { x: old.x + (target.x - old.x) * follow, y: old.y + (target.y - old.y) * follow, visible: true };
    });

    const side = SIDES[state.side];
    if (!side || !shownPoints.length) return;

    const unit = Math.max(width, height) / 640;  // 해상도에 비례한 굵기
    const accent = state.depth === 'DEEP' ? '#17c964' : '#ffcb1f';
    const [shoulder, hip, knee, ankle] =
        [side.shoulder, side.hip, side.knee, side.ankle].map((i) => shownPoints[i]);

    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // 무릎 높이 기준선: 엉덩이 주변에만 짧게
    if (hip?.visible && knee?.visible) {
        const reach = Math.hypot(hip.x - knee.x, hip.y - knee.y);
        ctx.save();
        ctx.strokeStyle = accent;
        ctx.globalAlpha = 0.85;
        ctx.lineWidth = 1.5 * unit;
        ctx.setLineDash([7 * unit, 6 * unit]);
        ctx.beginPath();
        ctx.moveTo(Math.min(hip.x, knee.x) - reach * 0.35, knee.y);
        ctx.lineTo(Math.max(hip.x, knee.x) + reach * 0.35, knee.y);
        ctx.stroke();
        ctx.restore();
    }

    if (!state.showKeypoints) return;

    // 반대쪽 다리를 먼저 흐리게, 판정에 쓰는 다리를 그 위에 또렷하게
    const other = state.side === 'left' ? SIDES.right : SIDES.left;
    drawLeg(ctx, other, unit, accent, false);
    drawLeg(ctx, side, unit, accent, true);

    if (hip?.visible && knee?.visible && ankle?.visible) drawKneeAngle(ctx, hip, knee, ankle, unit, accent);
}

/** 한쪽의 어깨-엉덩이-무릎-발목. primary: 판정 기준 다리 */
function drawLeg(ctx, side, unit, accent, primary) {
    const chain = [side.shoulder, side.hip, side.knee, side.ankle].map((i) => shownPoints[i]);
    const segments = chain.slice(1).map((end, i) => [chain[i], end])
        .filter(([from, to]) => from?.visible && to?.visible);
    const scale = primary ? 1 : 0.75;

    ctx.save();
    ctx.globalAlpha = primary ? 1 : 0.6;
    // 어두운 테두리 위에 선: 밝은 배경에서도 또렷함. 반대쪽은 하늘색으로 구분
    for (const [color, thickness] of [['rgba(0, 0, 0, 0.45)', 7], [primary ? '#ffffff' : '#5ac8fa', 3]]) {
        ctx.strokeStyle = color;
        ctx.lineWidth = thickness * unit * scale;
        for (const [from, to] of segments) {
            ctx.beginPath();
            ctx.moveTo(from.x, from.y);
            ctx.lineTo(to.x, to.y);
            ctx.stroke();
        }
    }

    chain.forEach((point, i) => {
        if (!point?.visible) return;
        const isHip = i === 1 && primary;
        ctx.beginPath();
        ctx.arc(point.x, point.y, (isHip ? 7 : 5) * unit * scale, 0, Math.PI * 2);
        ctx.fillStyle = isHip ? accent : '#111214';
        ctx.fill();
        ctx.lineWidth = 2 * unit * scale;
        ctx.strokeStyle = isHip ? '#ffffff' : primary ? accent : '#5ac8fa';
        ctx.stroke();
    });
    ctx.restore();
}

/** 무릎 각도를 호와 라벨로 표시 */
function drawKneeAngle(ctx, hip, knee, ankle, unit, accent) {
    const start = Math.atan2(hip.y - knee.y, hip.x - knee.x);
    let sweep = Math.atan2(ankle.y - knee.y, ankle.x - knee.x) - start;
    sweep = Math.atan2(Math.sin(sweep), Math.cos(sweep));  // 안쪽 각도 (-180 ~ 180도)
    const radius = 24 * unit;

    ctx.beginPath();
    ctx.moveTo(knee.x, knee.y);
    ctx.arc(knee.x, knee.y, radius, start, start + sweep, sweep < 0);
    ctx.closePath();
    ctx.save();
    ctx.globalAlpha = 0.25;
    ctx.fillStyle = accent;
    ctx.fill();
    ctx.restore();
    ctx.beginPath();
    ctx.arc(knee.x, knee.y, radius, start, start + sweep, sweep < 0);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2 * unit;
    ctx.stroke();

    // 라벨은 각도의 반대편(다리 바깥)에 배치
    const label = `${Math.round(Math.abs(sweep) * 180 / Math.PI)}°`;
    const away = start + sweep / 2 + Math.PI;
    const x = knee.x + Math.cos(away) * 42 * unit;
    const y = knee.y + Math.sin(away) * 42 * unit;
    ctx.font = `800 ${15 * unit}px "Segoe UI", sans-serif`;
    const boxWidth = ctx.measureText(label).width + 14 * unit;
    ctx.fillStyle = 'rgba(17, 18, 20, 0.8)';
    ctx.beginPath();
    ctx.roundRect(x - boxWidth / 2, y - 12 * unit, boxWidth, 24 * unit, 12 * unit);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, x, y + unit);
}

/** 카메라가 켜져 있는 동안 화면 주사율에 맞춰 다시 그림 */
function animatePose(run) {
    if (run !== state.cameraRun) return;
    if (!state.isPaused) drawPose();
    requestAnimationFrame(() => animatePose(run));
}

// ============================================================================
// 5. 화면 갱신
// ============================================================================

function setLink(text) {
    state.link = text;
    renderStatus();
}

/** 카메라 칸 제목 옆의 배지 하나에 연결 상태와 인식 상태를 함께 보여 준다 */
function renderStatus() {
    let text = 'OFF';
    let tone = '';
    if (state.link === 'DISCONNECTED') [text, tone] = ['연결 끊김', 'lost'];
    else if (state.cameraOn && state.link !== 'LIVE') [text, tone] = ['연결 중', 'warn'];
    else if (state.cameraOn && state.angle) [text, tone] = ['인식 중', 'on'];
    else if (state.cameraOn) [text, tone] = [state.guidance.includes('몸 전체') ? '다리 안 보임' : '사람 없음', 'warn'];
    $('status').textContent = text;
    $('live-badge').className = `live-badge ${tone}`;
}

function squatStatus() {
    if (!state.angle) return '--';
    if (state.counterState === 'READY') return 'READY';
    return state.counterState === 'DOWN' ? 'DOWN' : 'UP';
}

// 서버 안내 문구(squat_session.py)에 들어 있는 말에 맞춘 제목. 없으면 CHECK!
const GUIDANCE_TITLES = [
    ['깊숙이', 'GO LOWER!'],
    ['일어선 후', 'STAND UP!'],
    ['똑바로 선', 'STAND TALL!'],
    ['옆으로', 'TURN SIDE!'],
    ['물러나', 'STEP BACK!'],
    ['발끝까지', 'FULL BODY!'],
];

function cheerMessage(status) {
    if (state.judgeCalled) return ['JUDGE CALL', '헤드 저지를 기다려 주세요.'];
    if (state.unbroken) return ['UNBROKEN!', '쉬지 않고 해냈습니다.'];
    if (state.cameraError) return ['NO CAMERA', state.cameraError];
    if (state.repCount >= state.repTarget) return [clearTitle(), '목표를 달성했습니다.'];
    if (state.guidance) {
        const match = GUIDANCE_TITLES.find(([word]) => state.guidance.includes(word));
        return [match ? match[1] : 'CHECK!', state.guidance];
    }
    if (!state.cameraOn) return ['READY?', '카메라를 켜고 45도 대각선으로 서세요.'];
    if (status === 'DOWN') return ['GOOD REP!', '일어나면서 공을 던지세요.'];
    if (state.counterState === 'DESCENDING') return ['GO LOWER!', '초록색이 될 때까지 앉으세요.'];
    return ['KEEP GOING!', '정확한 자세로 목표 개수까지 진행하세요.'];
}

function render() {
    const status = squatStatus();
    const percent = Math.min(100, (state.repCount / state.repTarget) * 100);

    for (const [id, value] of [['left-angle', state.leftKnee], ['right-angle', state.rightKnee]]) {
        $(id).textContent = value ? `${Math.round(value)}°` : '--';
    }
    $('angle').textContent = state.angle ? `${Math.round(state.angle)}°` : '--°';
    all('.js-target').forEach((el) => { el.textContent = state.repTarget; });
    all('.js-progress').forEach((el) => { el.style.width = `${percent}%`; });
    all('.js-reps').forEach((el) => {
        if (state.repCount > Number(el.textContent)) {
            el.classList.remove('pulse');
            void el.offsetWidth; // 애니메이션 다시 시작
            el.classList.add('pulse');
        }
        el.textContent = state.repCount;
    });

    all('.rule-btn').forEach((btn) => btn.setAttribute('aria-pressed', btn.dataset.official === String(state.official)));
    $('tune-rule').textContent = state.official ? '(0.00 미만 통과)' : '(0.20 이하 또는 무릎 85° 이하 통과)';
    all('.js-rule-name').forEach((el) => { el.textContent = state.official ? '대회 규정' : '일반 기준'; });
    $('rule-desc').textContent = state.official
        ? '대회 규정대로 엄격하게 판정'
        : '무릎 높이까지 앉으면 인정';

    // 기준값 조정용 수치
    $('tune-depth').textContent = state.hipHeight?.toFixed(2) ?? '--';
    $('tune-facing').textContent = state.facing?.toFixed(2) ?? '--';

    renderStatus();

    // 입력 중인 칸은 서버 값으로 덮어쓰지 않음
    if (document.activeElement !== $('bib-input')) $('bib-input').value = state.bib;
    if (document.activeElement !== $('goal-input')) $('goal-input').value = state.repTarget;
    $('bib-display').textContent = `# ${state.bib || '------'}`;

    $('unbroken-btn').setAttribute('aria-pressed', state.unbroken);
    $('judge-call-btn').setAttribute('aria-pressed', state.judgeCalled);
    $('judge-call-label').textContent = state.judgeCalled ? '호출 중 · 눌러서 해제' : 'CALL HEAD JUDGE';

    const [title, text] = cheerMessage(status);
    $('cheer-title').textContent = title;
    $('cheer-text').textContent = text;

    const notice = state.cameraError || state.guidance;
    $('guidance-banner').textContent = notice;
    $('guidance-banner').hidden = !notice;
    $('guidance-banner').classList.toggle('centered', isSettingUp());

    renderTimer();
    checkGoal();
}

const CENTER_DELAY = 800;  // 다리를 잠깐 놓친 것만으로 문구가 가운데로 튀지 않게 함
let waitingSince = null;

/** 안내 문구를 화면 가운데에 둘 때: 카운트를 시작하기 전이거나,
 *  서 있는 동안의 전신 알림. 앉는 동안에는 판정 부위를 가리지 않게 위로 올림 */
function isSettingUp() {
    const cutOff = state.counterState === 'UP' && state.guidance.includes('발끝까지');
    const waiting = state.cameraOn && !state.isPaused
        && (cutOff || ['READY', 'UNKNOWN'].includes(state.counterState));
    if (!waiting) waitingSince = null;
    else waitingSince ??= performance.now();
    return waiting && performance.now() - waitingSince >= CENTER_DELAY;
}

let bannerTimer = null;

function checkGoal() {
    if (state.repCount < state.repTarget) {
        state.celebratedAt = 0;
        return;
    }
    if (state.celebratedAt) return;
    state.celebratedAt = state.repCount;
    const timed = state.timerOn && elapsedTime() > 0;
    if (timed) stopTimer();  // 목표를 채우면 기록 확정
    showBanner(clearTitle(), timed ? `기록 ${formatTime(elapsedTime())}` : '');
}

function clearTitle() {
    return `스쿼트 ${state.repTarget}개 클리어!`;
}

// 시간 측정: 심판이 시작 버튼을 누를 때부터 잰다
function elapsedTime() {
    const running = state.timerStartedAt === null ? 0 : performance.now() - state.timerStartedAt;
    return state.timerElapsed + running;
}

function formatTime(ms) {
    const tenths = Math.floor(ms / 100);
    const pad = (n) => String(n).padStart(2, '0');
    return `${pad(Math.floor(tenths / 600))}:${pad(Math.floor(tenths / 10) % 60)}.${tenths % 10}`;
}

function renderTime() {
    const text = formatTime(elapsedTime());
    all('.js-time').forEach((el) => { el.textContent = text; });
}

function renderTimer() {
    all('.js-timer').forEach((el) => { el.hidden = !state.timerOn; });
    $('timer-toggle-btn').hidden = state.timerOn;
    const running = state.timerStartedAt !== null;
    $('timer-btn').textContent = running ? '■ 정지' : state.timerElapsed ? '▶ 계속' : '▶ 시작';
    renderTime();
}

function stopTimer() {
    state.timerElapsed = elapsedTime();
    state.timerStartedAt = null;
    renderTimer();
}

function resetTimer() {
    state.timerElapsed = 0;
    state.timerStartedAt = null;
    renderTimer();
}

setInterval(() => { if (state.timerStartedAt !== null) renderTime(); }, 100);

function showBanner(title, text) {
    $('unbroken-title').textContent = title;
    $('unbroken-sub').textContent = text;
    $('unbroken-banner').hidden = false;
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(() => { $('unbroken-banner').hidden = true; }, 2000);
}

// ============================================================================
// 6. 조작
// ============================================================================

function setMode(mode) {
    document.body.dataset.mode = mode;
    // 심판이 UNBROKEN을 선언한 뒤 선수 화면으로 처음 넘어가면 팝업을 한 번 더 보여 준다
    if (mode === 'athlete' && state.unbroken && state.unbrokenUnseen) {
        state.unbrokenUnseen = false;
        showUnbrokenBanner();
    }
}

function showUnbrokenBanner() {
    showBanner('UNBROKEN!', state.bib ? `BIB ${state.bib}` : '');
}

function openBoard(mode) {
    setMode(mode);
    $('home').hidden = true;
    $('board').hidden = false;
    startCamera();
}

function openHome() {
    $('board').hidden = true;
    $('home').hidden = false;
    stopCamera();
}

/** 일시정지 중에는 프레임을 서버로 보내지 않는다 */
function togglePause() {
    if (!state.cameraOn) return;
    state.isPaused = !state.isPaused;
    const video = $('video-feed');
    if (state.isPaused) video.pause(); else video.play();
    $('pause-overlay').hidden = !state.isPaused;
    $('pause-btn').textContent = state.isPaused ? '▶ RESUME' : '⏸ PAUSE';
}

async function adjustReps(path) {
    const data = await post(path);
    if (!data) return;
    state.repCount = data.rep_count;
    render();
}

all('.mode-card').forEach((btn) => btn.addEventListener('click', () => openBoard(btn.dataset.mode)));
all('.tab').forEach((btn) => btn.addEventListener('click', () => setMode(btn.dataset.mode)));
/** 카메라가 켜져 있으면 실수로 판정이 끊기지 않게 확인한다 */
function confirmHome() {
    if (state.cameraOn && !confirm('홈으로 나가면 카메라가 꺼집니다. 나갈까요?')) return;
    openHome();
}

$('home-btn').addEventListener('click', confirmHome);
$('home-icon-btn').addEventListener('click', confirmHome);

$('start-btn').addEventListener('click', (e) => {
    e.stopPropagation(); // 영상 클릭(일시정지)과 중복 실행 방지
    startCamera();
});
// 카메라 영상의 실제 비율을 CSS에 알려 줘서 카메라 칸 모양을 맞춘다
$('video-feed').addEventListener('resize', (e) => {
    const { videoWidth, videoHeight } = e.target;
    if (videoWidth) $('video-frame').style.setProperty('--video-ratio', videoWidth / videoHeight);
});
$('video-frame').addEventListener('click', togglePause);
$('pause-btn').addEventListener('click', togglePause);
$('keypoints-btn').addEventListener('click', () => {
    state.showKeypoints = !state.showKeypoints;
    $('keypoints-btn').textContent = state.showKeypoints ? 'POSE: ON' : 'POSE: OFF';
    drawPose();
});

$('no-rep-btn').addEventListener('click', () => adjustReps('/api/no-rep'));
$('add-rep-btn').addEventListener('click', () => adjustReps('/api/add-rep'));
$('reset-btn').addEventListener('click', () => {
    if (!confirm('개수를 리셋하시겠습니까?')) return;
    state.unbroken = false;
    resetTimer();
    adjustReps('/api/reset-counter');
});
$('timer-btn').addEventListener('click', () => {
    if (state.timerStartedAt !== null) {
        stopTimer();
        return;
    }
    state.timerStartedAt = performance.now();
    renderTimer();
});
$('timer-toggle-btn').addEventListener('click', () => {
    state.timerOn = true;
    renderTimer();
});
$('timer-off-btn').addEventListener('click', () => {
    if (elapsedTime() > 0 && !confirm('시간 측정을 끄면 기록이 지워집니다. 끌까요?')) return;
    state.timerOn = false;
    resetTimer();
});
$('unbroken-btn').addEventListener('click', () => {
    state.unbroken = !state.unbroken;  // 다시 누르면 취소
    state.unbrokenUnseen = state.unbroken;
    if (state.unbroken) showUnbrokenBanner();
    render();
});
$('judge-call-btn').addEventListener('click', () => {
    state.judgeCalled = !state.judgeCalled;
    render();
});

all('.rule-btn').forEach((btn) => btn.addEventListener('click', async () => {
    const data = await post('/api/set-mode', { official: btn.dataset.official === 'true' });
    if (data) state.official = data.official;
    render();
}));

$('goal-input').addEventListener('change', async (e) => {
    const goal = parseInt(e.target.value, 10);
    const data = goal > 0 ? await post('/api/set-goal', { goal }) : null;
    if (data) state.repTarget = data.rep_target;
    e.target.blur();
    render();
});

$('bib-input').addEventListener('input', (e) => {
    e.target.value = e.target.value.replace(/\D/g, '');
});
$('bib-input').addEventListener('change', async (e) => {
    const data = e.target.value ? await post('/api/set-athlete', { name: e.target.value }) : null;
    if (data) state.bib = data.athlete_name;
    e.target.blur();
    render();
});

// 사용법 안내: 실제 화면을 비추며 5단계로 설명한다. 카메라는 켜지 않는다.
// 이 기기에서 처음 접속하면 열고, 닫은 뒤에는 '사용법 보기'로만 연다
const TOUR_KEY = 'absc-tour-seen';
const TOUR_MODE_NAMES = { home: '모드 선택', judge: '심판 모드', athlete: '선수 모드' };
const TOUR_STEPS = [
    {
        view: 'home',
        targets: [['.mode-cards']],
        title: '먼저 <em>사용 모드</em>를 선택하세요',
        text: '심판은 판정을 관리하고, 선수는 개수를 확인합니다.',
    },
    {
        view: 'judge',
        targets: [['.camera-card .rule-switch']],
        title: '스쿼트 <em>판정 기준</em>을 선택하세요',
        text: '대회 규정은 엉덩이가 무릎보다 아래까지 내려가야 인정합니다.',
    },
    {
        view: 'judge',
        targets: [['.judge-actions'], ['#reset-btn']],
        title: '실시간으로 <em>스쿼트 깊이를 판정</em>하세요',
        text: '개수는 자동으로 올라가고, 틀린 판정은 버튼으로 바로잡습니다.',
    },
    {
        view: 'judge',
        targets: [['#unbroken-btn'], ['#judge-call-btn']],
        title: '<em>UNBROKEN</em>과 <em>심판 호출</em>',
        text: '쉬지 않고 해냈으면 UNBROKEN 달성을,\n헤드 저지가 필요하면 CALL HEAD JUDGE를 누르세요.',
    },
    {
        view: 'athlete',
        targets: [['.video-frame'], ['.side.athlete-only']],
        title: '전신이 보이게 <em>45도 대각선</em>으로 서 주세요',
        text: '선수 모드는 개수를 크게 보여 줍니다. 카메라는 무릎~허리\n높이에 두세요. 측면도 가능, 정면은 세지 않습니다.',
    },
];
let tourStep = 0;
let tourReturn = null;  // 안내를 열기 전 화면

function showView(view) {
    $('home').hidden = view !== 'home';
    $('board').hidden = view === 'home';
    if (view !== 'home') document.body.dataset.mode = view;
}

/** 사각형들을 모두 감싸는 사각형 하나 */
function unionOf(rects) {
    const left = Math.min(...rects.map((r) => r.left));
    const top = Math.min(...rects.map((r) => r.top));
    return {
        left,
        top,
        width: Math.max(...rects.map((r) => r.left + r.width)) - left,
        height: Math.max(...rects.map((r) => r.top + r.height)) - top,
    };
}

/** 비출 요소들을 감싸는 사각형 (여백 포함) */
function boundsOf(selectors) {
    const around = unionOf(selectors.map((s) => document.querySelector(s).getBoundingClientRect()));
    const pad = 6;
    return {
        left: around.left - pad,
        top: around.top - pad,
        width: around.width + pad * 2,
        height: around.height + pad * 2,
    };
}

/** 설명 카드는 비추는 곳 바로 옆(아래·위·사이)에 붙여 둔다. 자리가 없으면 가장 덜 가리는 곳 */
function placeTourCard(holes) {
    const card = $('tour-card');
    const { offsetWidth: width, offsetHeight: height } = card;
    const { clientWidth, clientHeight } = $('guide');
    const edge = 12;
    const space = 20;  // 비추는 곳과 카드 사이
    const middle = (clientWidth - width) / 2;
    const centerX = (r) => r.left + r.width / 2 - width / 2;
    const centerY = (r) => r.top + r.height / 2 - height / 2;
    const below = (r) => [centerX(r), r.top + r.height + space];
    const above = (r) => [centerX(r), r.top - height - space];
    const beside = (r) => [[r.left - width - space, centerY(r)], [r.left + r.width + space, centerY(r)]];
    const around = unionOf(holes);
    const spots = [below(around), above(around)];
    if (holes.length === 2) {
        const [upper, lower] = [...holes].sort((a, b) => a.top - b.top);
        spots.push([middle, (upper.top + upper.height + lower.top) / 2 - height / 2]);
    }
    spots.push(...beside(around), ...holes.flatMap((h) => [below(h), above(h)]),
        [middle, clientHeight - height - edge], [middle, edge]);

    const clamp = (value, size, limit) => Math.max(edge, Math.min(value, limit - size - edge));
    const overlap = (a, size, b, length) => Math.max(0, Math.min(a + size, b + length) - Math.max(a, b));
    const covered = ([x, y]) => holes.reduce(
        (sum, h) => sum + overlap(x, width, h.left, h.width) * overlap(y, height, h.top, h.height), 0);
    const [x, y] = spots
        .map(([left, top]) => [clamp(left, width, clientWidth), clamp(top, height, clientHeight)])
        .reduce((best, spot) => (covered(spot) < covered(best) ? spot : best));
    card.style.left = `${x}px`;
    card.style.top = `${y}px`;
}

function drawSpotlight() {
    const holes = TOUR_STEPS[tourStep].targets.map(boundsOf);
    const shape = (hole, attrs) => {
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        Object.entries({ x: hole.left, y: hole.top, width: hole.width, height: hole.height, rx: 18, ...attrs })
            .forEach(([key, value]) => rect.setAttribute(key, value));
        return rect;
    };
    $('tour-holes').replaceChildren(...holes.map((h) => shape(h, {})));
    $('tour-rings').replaceChildren(...holes.map((h) => shape(h, { class: 'tour-ring' })));
    placeTourCard(holes);
}

function showTourStep(step) {
    tourStep = step;
    const { view, targets, title, text } = TOUR_STEPS[step];
    const last = step === TOUR_STEPS.length - 1;
    showView(view);
    $('tour-count').textContent = `${step + 1} / ${TOUR_STEPS.length}`;
    $('tour-mode').textContent = TOUR_MODE_NAMES[view];
    $('tour-mode').dataset.view = view;
    all('.tour-dots i').forEach((dot, i) => dot.classList.toggle('on', i <= step));
    $('tour-title').innerHTML = title;  // TOUR_STEPS의 고정 문구만 들어감
    $('tour-text').textContent = text;
    $('guide-prev').hidden = step === 0;
    $('guide-skip').style.visibility = last ? 'hidden' : 'visible';
    $('guide-next').textContent = last ? '시작하기 ›' : '다음 ›';
    scrollToHoles(targets);
    drawSpotlight();
}

/** 세로 화면에서는 비출 곳과 설명 카드가 함께 보이도록 화면을 내린다.
    비출 곳의 위쪽이 화면 밖으로 밀리지는 않게 한다 */
function scrollToHoles(targets) {
    window.scrollTo(0, 0);
    const { top, height } = unionOf(targets.map(boundsOf));
    const short = top + height + $('tour-card').offsetHeight + 32 - $('guide').clientHeight;
    if (short > 0) window.scrollBy(0, Math.max(0, Math.min(short, top - 6)));
}

function openGuide() {
    tourReturn = { home: !$('home').hidden, mode: document.body.dataset.mode };
    document.body.classList.add('touring');
    $('guide').showModal();
    showTourStep(0);
    $('guide-next').focus();
}

function guideSeen() {
    try { return localStorage.getItem(TOUR_KEY) === '1'; } catch (error) { return false; }
}

all('.guide-open').forEach((btn) => btn.addEventListener('click', openGuide));
$('guide-skip').addEventListener('click', () => $('guide').close());
$('guide-prev').addEventListener('click', () => showTourStep(tourStep - 1));
function nextTourStep() {
    if (tourStep < TOUR_STEPS.length - 1) showTourStep(tourStep + 1);
    else $('guide').close();
}
$('guide-next').addEventListener('click', nextTourStep);
// 버튼이 아닌 곳은 어디를 눌러도 다음으로. 버튼은 각자의 동작만 한다
$('guide').addEventListener('click', (event) => {
    if (!event.target.closest('button')) nextTourStep();
});
// 건너뛰기, 시작하기, Esc 모두 여기를 거친다
$('guide').addEventListener('close', () => {
    document.body.classList.remove('touring');
    showView(tourReturn.home ? 'home' : tourReturn.mode);
    document.body.dataset.mode = tourReturn.mode;
    window.scrollTo(0, 0);
    try { localStorage.setItem(TOUR_KEY, '1'); } catch (error) { /* 저장이 막힌 브라우저 */ }
});
['resize', 'scroll'].forEach((type) => window.addEventListener(type, () => {
    if ($('guide').open) drawSpotlight();
}));
if (!guideSeen()) openGuide();

// 새로고침해도 횟수, 목표, 배번을 이어서 표시
(async function initialize() {
    try {
        const response = await api('/api/data');
        if (response.ok) {
            const data = await response.json();
            state.celebratedAt = data.rep_count >= data.rep_target ? data.rep_count : 0;
            applyData(data);
        }
    } catch (error) {
        console.error('상태 불러오기 실패:', error);
    }
})();
