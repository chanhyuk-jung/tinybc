import * as THREE from "three";
import { XRButton } from "three/addons/webxr/XRButton.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

let prev_action;
let action;

let state;

let frameRate;

let prev_time = performance.now();

let pingInterval;

// Websocket

function connect(wsUri) {
  const websocket = new WebSocket(wsUri);

  websocket.addEventListener("open", () => {
    websocket.send(JSON.stringify({ type: "init", hz: frameRate }));

    pingInterval = setInterval(() => {
      if (state === "ready") {
        websocket.send(
          JSON.stringify({ type: "ping", time: performance.timeOrigin + performance.now() }),
        );
      }
    }, 1000);
  });

  websocket.addEventListener("close", () => {
    clearInterval(pingInterval);
  });

  websocket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);

    if (message["type"] == "state") {
      state = message["state"];
    }
  });

  return websocket;
}

const wsUri = `ws://${window.location.hostname}:8765`;
let websocket;

// Renderer

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.xr.enabled = true;

document.body.appendChild(renderer.domElement);
document.body.appendChild(XRButton.createButton(renderer));

renderer.xr.addEventListener("sessionstart", () => {
  const session = renderer.xr.getSession();
  session.addEventListener("visibilitychange", onVisibilityChange);

  frameRate = session.frameRate;

  websocket = connect(wsUri);
});

renderer.xr.addEventListener("sessionend", () => {
  websocket.close(1000, "end");
});

function onVisibilityChange(event) {
  switch (event.session.visibilityState) {
    case "visible":
      frameRate = event.session.framerRate;

      websocket = connect(wsUri);

    case "visibile-blurred":
      websocket.close(1000, "blurred");
      state = null;
      action = null;

    case "hidden":
      websocket.close(1000, "hidden");
      state = null;
      action = null;
  }
}

function resizeRendererToDisplaySize(renderer) {
  const canvas = renderer.domElement;
  const needResize = canvas.width !== window.innerWidth || canvas.height !== window.innerHeight;
  if (needResize) {
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(window.innerWidth, window.innerHeight);
  }

  return needResize;
}

// Scene

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x222222);

// Camera

const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.01, 50);
camera.position.set(0, 1.6, 3);

// Controls

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.2, -0.8);
controls.update();

// Lights

scene.add(new THREE.HemisphereLight(0x888877, 0x777788, 3));

const dirLight = new THREE.DirectionalLight(0xffffff, 3);
dirLight.position.set(1, 3, 2);
scene.add(dirLight);

// Controllers

const controller0 = addController(0);
const controller1 = addController(1);

function addController(index) {
  const controller = renderer.xr.getController(index);

  controller.addEventListener("connected", onConnected);
  controller.addEventListener("disconnected", onDisconnected);

  controller.addEventListener("squeezestart", onSqueezeStart);
  controller.addEventListener("squeezeend", onSqueezeEnd);

  controller.userData.inputSource = null;
  scene.add(controller);

  return controller;
}

function onConnected(event) {
  this.userData.inputSource = event.data;
}

function onDisconnected() {
  this.userData.inputSource = null;
}

function onSqueezeStart() {
  if (state === "ready") {
    action = "start";
  }
}

function onSqueezeEnd() {
  if (state === "recording") {
    action = "cancel";
  }
}

function getPose(controller) {
  let hand = null;

  const inputSource = controller.userData.inputSource;

  if (inputSource != null) {
    hand = inputSource.handedness;
  }

  const position = controller.position;
  const quaternion = controller.quaternion;

  const pose = {
    position: [position.x, position.y, position.z],
    quaternion: [quaternion.x, quaternion.y, quaternion.z, quaternion.w],
  };

  if (controller.hasLinearVelocity && controller.hasAngularVelocity) {
    const velocity = controller.linearVelocity;
    pose["velocity"] = [velocity.x, velocity.y, velocity.z];

    const omega = controller.angularVelocity;
    pose["angular_velocity"] = [omega.x, omega.y, omega.z];
  }

  return { pose, hand };
}

function handleController(controller, message) {
  const inputSource = controller.userData.inputSource;

  if (controller.visible) {
    const { pose, hand } = getPose(controller);

    if (inputSource !== null) {
      const trigger = inputSource.gamepad.buttons[0];
      const aButton = inputSource.gamepad.buttons[4];

      if (aButton.pressed && state === "recording") {
        action = "save";
      }

      if (state === "saving" || state === "canceling") {
        const hapticActuators = inputSource.gamepad.hapticActuators;

        const actuator = hapticActuators[0];

        if (actuator) {
          actuator.pulse(1.0, 100);
        }
      }

      const buttonState = ({ pressed, touched, value }) => ({ pressed, touched, value });

      message[hand] = { ...pose, trigger: buttonState(trigger) };
    }
  }
}

function update(time) {
  let message = {
    time: (performance.timeOrigin + time) * 0.001,
    delta: (time - prev_time) * 0.001,
  };

  if (state === "recording" && prev_action === "start") {
    action = "record";
  }

  handleController(controller0, message);
  handleController(controller1, message);

  message["type"] = action;

  const shouldSend = prev_action !== action || (action === "record" && action !== null);
  if (websocket?.readyState === WebSocket.OPEN && shouldSend) {
    websocket.send(JSON.stringify(message));
  }

  prev_time = time;
  prev_action = action;
}

function animate(time) {
  update(time);

  // Render

  if (!renderer.xr.isPresenting && resizeRendererToDisplaySize(renderer)) {
    const canvas = renderer.domElement;
    camera.aspect = canvas.clientWidth / canvas.clientHeight;
    camera.updateProjectionMatrix();
  }

  renderer.render(scene, camera);
}

renderer.setAnimationLoop(animate);
