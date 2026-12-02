const picker = document.querySelector('#lang');
let preference = 'both';
try { preference = localStorage.getItem('encore-language') || 'both' } catch {}
function showLanguage(value) {
  picker.value = value;
  document.documentElement.dataset.lang = value;
  document.documentElement.lang = value === 'en' ? 'en' : 'ko';
}
showLanguage(preference);
picker.addEventListener('change', () => {
  showLanguage(picker.value);
  try { localStorage.setItem('encore-language', picker.value) } catch {}
});
const wave = document.querySelector('#wave');
if (wave) {
  const phases = [
    ['01:25','반응 15초 전. 카메라가 켜져 있으면 최근 영상 조각이 로컬 버퍼에 순환 저장된다.','Fifteen seconds before the reaction, recent camera footage is cycling through the local buffer.'],
    ['01:40','첫 웃음이 감지됐다. OPEN이 1:25부터 영상을 보호하고, 종료 시각을 1:50으로 잡는다.','The first laugh opens an event. The client protects footage from 1:25 and sets the initial end to 1:50.'],
    ['01:44','두 번째 감지가 같은 이벤트를 갱신한다. 종료 시각이 5초 늘어나 1:55가 된다.','A second detection updates the same event, extending the end by five seconds to 1:55.'],
    ['01:55','FINAL을 받고 필요한 후속 영상이 모이면, 1:25~1:55 구간을 하나의 로컬 WebM 파일로 저장한다.','Once FINAL arrives and the trailing footage is available, the PC exports 1:25–1:55 as one local WebM.']
  ];
  for (let i = 0; i < 80; i++) {
    const bar = document.createElement('b');
    bar.style.height = (7 + Math.abs(Math.sin(i*1.4)*Math.cos(i*.2))*(i>36 && i<57 ? 48 : 16))+'px';
    wave.append(bar);
  }
  function selectPhase(index) {
    const [time,ko,en] = phases[index];
    document.querySelector('#clock').textContent = time;
    document.querySelector('#explain').innerHTML = '<span lang="ko">'+ko+'</span><span lang="en">'+en+'</span>';
    document.querySelectorAll('[data-p]').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    [...wave.children].forEach((b,i)=>b.classList.toggle('on',i<=[0,40,51,79][index]));
  }
  document.querySelectorAll('[data-p]').forEach((b,i)=>b.addEventListener('click',()=>selectPhase(i)));
  selectPhase(1);
}
