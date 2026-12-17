const DOOR_KEYS = ['fl', 'fr', 'rl', 'rr'];

export function createUI(handlers) {
  const $ = (sel) => document.querySelector(sel);
  const app = $('#app');
  const panelToggle = $('#panelToggle');
  const slider = $('#steerSlider');
  const steerValue = $('#steerValue');
  const openCount = $('#openCount');
  const walkHud = $('#walkHud');
  const toastEl = $('#toast');
  const loader = $('#loader');
  const loaderStatus = $('#loaderStatus');

  const doorBtns = [...document.querySelectorAll('[data-action="door"]')];
  const viewBtns = [...document.querySelectorAll('[data-action="view"]')];
  const toggleBtns = new Map(
    [...document.querySelectorAll('[data-action="hatch"], [data-action="headlights"], [data-action="taillights"], [data-action="turntable"], [data-action="explode"], [data-action="walk"]')]
      .map((el) => [el.dataset.action, el]),
  );

  function setPanelCollapsed(collapsed) {
    app.classList.toggle('panel-collapsed', collapsed);
    panelToggle.setAttribute('aria-expanded', String(!collapsed));
    panelToggle.setAttribute('aria-label', collapsed ? 'Show vehicle controls' : 'Hide vehicle controls');
    panelToggle.title = collapsed ? 'Show controls' : 'Hide controls';
  }

  if (window.innerWidth <= 900) setPanelCollapsed(true);

  panelToggle.addEventListener('click', () => {
    setPanelCollapsed(!app.classList.contains('panel-collapsed'));
  });

  document.addEventListener('click', (event) => {
    const el = event.target.closest('[data-action]');
    if (!el) return;
    const action = el.dataset.action;
    switch (action) {
      case 'door':
        handlers.toggleDoor(el.dataset.door);
        break;
      case 'hatch':
        handlers.toggleHatch();
        break;
      case 'steer-left':
        handlers.nudgeSteer(1);
        break;
      case 'steer-right':
        handlers.nudgeSteer(-1);
        break;
      case 'headlights':
        handlers.toggleHeadlights();
        break;
      case 'taillights':
        handlers.toggleTaillights();
        break;
      case 'turntable':
        handlers.toggleTurntable();
        break;
      case 'explode':
        handlers.toggleExplode();
        break;
      case 'walk':
        handlers.toggleWalk();
        break;
      case 'reset':
        handlers.reset();
        break;
      case 'view':
        handlers.setView(el.dataset.view);
        break;
      case 'zoom-in':
        handlers.zoom(1);
        break;
      case 'zoom-out':
        handlers.zoom(-1);
        break;
      default:
        break;
    }
  });

  // Positive steer is a left turn. The slider runs left→right visually, so invert its value.
  slider.addEventListener('input', () => {
    handlers.setSteer(-Number(slider.value));
  });

  let toastTimer = 0;
  function toast(message) {
    toastEl.textContent = message;
    toastEl.classList.add('is-visible');
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => toastEl.classList.remove('is-visible'), 1800);
  }

  function formatSteer(steer) {
    if (steer === 0) return '0°';
    const abs = Math.abs(Math.round(steer));
    return steer > 0 ? `L ${abs}°` : `R ${abs}°`;
  }

  function sync(state, activeView = null) {
    let open = 0;
    for (const btn of doorBtns) {
      const isOpen = Boolean(state.doors[btn.dataset.door]);
      btn.classList.toggle('is-active', isOpen);
      btn.setAttribute('aria-pressed', String(isOpen));
      const label = btn.querySelector('.door-state');
      if (label) label.textContent = isOpen ? 'Open' : 'Closed';
      if (isOpen) open += 1;
    }
    if (state.hatch) open += 1;
    openCount.textContent = open === 0 ? 'All closed' : `${open} / 5 open`;

    for (const [action, btn] of toggleBtns) {
      const active = Boolean(state[action]);
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    slider.value = String(-state.steer);
    const pct = ((30 - state.steer) / 60) * 100;
    slider.style.setProperty('--fill', `${pct}%`);
    steerValue.textContent = formatSteer(state.steer);

    for (const btn of viewBtns) {
      btn.classList.toggle('is-active', btn.dataset.view === activeView);
    }

    app.classList.toggle('is-walking', Boolean(state.walk));
    app.classList.toggle('is-turntable', Boolean(state.turntable));
    walkHud.setAttribute('aria-hidden', String(!state.walk));
  }

  function setLoaderStatus(text) {
    if (loaderStatus) loaderStatus.textContent = text;
  }

  function ready() {
    app.classList.add('is-ready');
    if (loader) {
      loader.setAttribute('aria-hidden', 'true');
      window.setTimeout(() => loader.remove(), 1200);
    }
  }

  return { sync, toast, setLoaderStatus, ready, setPanelCollapsed };
}
