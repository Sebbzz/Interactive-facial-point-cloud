// ============================================================
// CANVAS DUAL FACIAL — NUBE DE PUNTOS
// Un solo canvas (LIVE: camara real + efecto) con un menu lateral fijo
// a la derecha. Sin interaccion manual sobre ningun canvas: todo se
// ajusta desde los sliders del menu.
// ============================================================
//
// Arquitectura:
//   [Python / Main.py] -> UNICO dueno de la camara fisica. Hace tracking
//                          + OSC (/face/mesh, 468 pts) y ADEMAS vuelca
//                          cada frame crudo a frame_share/latest.jpg
//                          (escritura atomica: tmp + rename).
//   [Processing / este sketch] -> lee ese .jpg con loadImage() para
//                                  mostrarlo en LIVE. /face/mesh es el
//                                  ancla espacial del efecto.
//
// Efecto — nube de puntos/pixelacion gruesa muestreada del video: color
// real de camara por celda, tamano segun brillo, y un tinte calido/frio
// segun la profundidad real (z) del landmark mas cercano a esa celda.
// DOS capas siempre activas apenas hay rostro detectado, cada una con su
// propia parametrizacion (pointsParamsFace/pointsParamsBg, sub-tab
// "Rostro"/"Fondo" en el menu):
//   Rostro — recortada con precision a la silueta real de la cara
//            (updateFaceMask(), triangulos de MeshFaces.pde proyectados
//            a la pose EN VIVO) -- no un recuadro, cubre exactamente la
//            malla de vertices.
//   Fondo  — cubre TODO el panel LIVE, sin mascara.
// Ambas comparten Motion (estela que sigue el movimiento, por region,
// ver applyMotionFade()) y FPS (fotogramas por segundo del sketch
// completo, compartido, ver fpsParam).
//
// Menu (columna fija a la derecha, ancho constante MENU_W):
//   arriba — sub-tab "Rostro"/"Fondo".
//   medio  — sliders EN VIVO (FloatParam): arrastrar un handle cambia
//            el parametro de inmediato. El acceso normalizado
//            (norm()/setFromNorm()) esta pensado para, mas adelante,
//            mapear cada slider a un CC de MIDI (pedido a futuro, no
//            implementado aun).
//   abajo  — "Emerger": genera una configuracion curada nueva.
// ============================================================

import oscP5.*;
import netP5.*;
import java.io.File;


// ============================================================
// CONFIGURACION
// ============================================================
final boolean USE_FULLSCREEN = false;   // true = pantalla completa
final int WINDOW_W = 1500;              // liveW (1280, resolucion nativa de camara) + MENU_W (220)
final int WINDOW_H = 720;               // resolucion nativa de camara (ver Main.py)

final int OSC_PORT = 9005;              // debe coincidir con tracking_python/Main.py
final int MESH_LANDMARK_COUNT = 468;    // MeshFaces.pde / Main.py
final int OSC_TIMEOUT_MS = 1500;

final int MENU_W = 220;                 // ancho fijo del menu lateral, a la derecha del canvas LIVE
final int MENU_PAD = 20;                // margen interno del menu
final float MENU_ROW_H = 33;            // alto compacto de cada fila de slider
final float MENU_TRACK_OFFSET_Y = 20;   // de la parte de arriba de la fila al track del slider
final float MENU_BTN_H = 34;            // alto de "Emerger"
final float MENU_SUBTAB_GAP = 14;       // separacion entre el titulo del menu y el sub-tab Rostro/Fondo
final float MENU_SUBTAB_H = 30;         // alto de los botones Rostro/Fondo
final float MENU_SUBTAB_TO_SLIDERS_GAP = 16;  // separacion entre el sub-tab y la primera fila de slider
final float MENU_MODE_H = 30;           // alto del selector de modo gramatical

final String FRAME_SHARE_PATH = "../frame_share/latest.jpg";  // escrito por Main.py (share_frame())
final int SEQUENCE_DURATION_MS = 3000;        // grabacion corta para GIF/postproduccion
final int SEQUENCE_CAPTURE_FPS = 12;          // limitar escritura evita castigar el render
final int SEQUENCE_FRAME_INTERVAL_MS = 1000 / SEQUENCE_CAPTURE_FPS;

// Rangos base de PUNTOS -- los sliders (pointsParamsFace/pointsParamsBg)
// escalan/mapean sobre estos valores base, no los reemplazan.
final int   POINTS_CELL_MIN = 6;         // celda mas chica (Densidad al maximo)
final int   POINTS_CELL_MAX = 28;        // celda mas grande (Densidad al minimo)
final int   POINTS_MARGIN = 24;          // margen extra alrededor del bbox de la cara (capa Rostro)
final float POINTS_MIN_SIZE = 2;         // diametro base de punto en la celda mas oscura
final float POINTS_MAX_SIZE = 13;        // diametro base de punto en la celda mas brillante
final color POINTS_TINT_NEAR = color(255, 140, 90);  // calido: landmark mas cerca de camara (z mayor)
final color POINTS_TINT_FAR  = color(70, 110, 200);  // frio: landmark mas lejos (z menor)
final float POINTS_TINT_STRENGTH = 0.35; // cuanto del tinte de profundidad se mezcla con el color real
final float MOTION_FADE_MAX = 0.95;      // Motion=1 -> retiene 95% del alpha por frame (estela larga)
final float BODY_SMOOTH = 0.18;          // suavizado de senales corporales derivadas de la malla
final float BODY_DECAY = 0.90;           // decaimiento suave cuando no hay rostro
final float GRAMMAR_MAX_EXTRA_SCATTER = 18;


// ============================================================
// ESTADO — tracking en vivo (llega por OSC). Ancla espacial del efecto.
// volatile: el hilo OSC escribe, draw() lee.
// ============================================================
volatile boolean faceDetected = false;
volatile PVector[] meshLive = null;   // null hasta el primer /face/mesh
volatile int lastOscMillis = -100000;


// ============================================================
// PARAMETRO EN VIVO — control reusable para el panel de sliders.
// El acceso normalizado (norm()/setFromNorm()) es deliberado: es la
// misma forma que necesitaria un mapeo a CC de MIDI mas adelante,
// sin tener que rediseñar nada (spoiler del usuario, no implementado
// todavia).
// ============================================================
class FloatParam {
  String label;
  float minV, maxV, value;
  FloatParam(String label, float minV, float maxV, float value) {
    this.label = label; this.minV = minV; this.maxV = maxV; this.value = value;
  }
  float norm() { return (value - minV) / (maxV - minV); }
  void setFromNorm(float n) { value = lerp(minV, maxV, constrain(n, 0, 1)); }
}


// ============================================================
// EFECTO PUNTOS — sin interaccion manual: dos capas siempre activas,
// mismo tipo de filtro (nube de puntos) pero con parametrizacion propia
// cada una:
//   Rostro — recortada con precision a la silueta de la cara en vivo
//            (pointsParamsFace).
//   Fondo  — cubre TODO el panel LIVE (pointsParamsBg).
// Cada region tiene ademas su propio Motion (estela, ver
// applyMotionFade()). FPS es un parametro compartido entre ambas
// (fpsParam, fuera de los arrays de region).
// ============================================================
final int PP_DENSITY = 0, PP_SCALE = 1, PP_SCATTER = 2, PP_OPACITY = 3, PP_MOTION = 4;
FloatParam[] pointsParamsFace = {
  new FloatParam("Densidad",     0,    1,    0.5),
  new FloatParam("Escala",       0.4,  2.5,  1.0),
  new FloatParam("Turbulencia",  0,    1,    0.0),
  new FloatParam("Opacidad",     0.2,  1.0,  1.0),
  new FloatParam("Estela",       0,    1,    0.0)
};
FloatParam[] pointsParamsBg = {
  new FloatParam("Densidad",     0,    1,    0.5),
  new FloatParam("Escala",       0.4,  2.5,  1.0),
  new FloatParam("Turbulencia",  0,    1,    0.0),
  new FloatParam("Opacidad",     0.2,  1.0,  1.0),
  new FloatParam("Estela",       0,    1,    0.0)
};
FloatParam fpsParam = new FloatParam("FPS", 5, 120, 60);   // compartido: no es "por region"
FloatParam grammarReactivityParam = new FloatParam("Reactividad", 0, 1, 0.55);
FloatParam grammarVariationParam  = new FloatParam("Variacion",   0, 1, 0.35);
FloatParam grammarEvolutionParam  = new FloatParam("Evolucion",   0, 1, 0.30);
FloatParam grammarSeedParam       = new FloatParam("Semilla",     0, 999, 137);
FloatParam contrastParam          = new FloatParam("Contraste",   0, 1, 0.70);
FloatParam videoParam             = new FloatParam("Video",       0, 1, 0.18);

final String[] POINTS_REGIONS = { "Rostro", "Fondo" };
int pointsRegion = 0;   // 0=Rostro, 1=Fondo -- que sub-tab esta visible/editable en el menu

final String[] GRAMMAR_MODES = { "Calma", "Pulso", "Eco", "Ruptura", "Presencia" };
int grammarModeIndex = 0;

final String[] COLOR_MODES = { "Camara", "Blanco", "Azul", "Ambar", "Neon", "Hielo", "Fuego", "Grafito" };
final int COLOR_CAMERA = 0, COLOR_WHITE = 1, COLOR_BLUE = 2, COLOR_AMBER = 3;
final int COLOR_NEON = 4, COLOR_ICE = 5, COLOR_FIRE = 6, COLOR_GRAPHITE = 7;
int colorModeIndex = COLOR_WHITE;

final int POINTS_BG_TINT_STEP = 6;   // decimar 1 de cada 6 landmarks como referencia de tinte/profundidad
                                      // del Fondo -- evita escanear 468 puntos por celda en un canvas completo

// Combina los 5 parametros del tab activo (Rostro o Fondo) + controles
// compositivos compartidos -- asi el resto del menu (dibujo,
// hit-test, arrastre de slider) recorre el array que sea sin saber nada
// de la separacion Rostro/Fondo. Los elementos son las mismas
// referencias de FloatParam, asi que arrastrar un slider sigue mutando
// el objeto real sin pasos extra.
FloatParam[] activeParams() {
  FloatParam[] region = (pointsRegion == 0) ? pointsParamsFace : pointsParamsBg;
  FloatParam[] combined = new FloatParam[region.length + 5];
  arrayCopy(region, combined);
  combined[region.length    ] = grammarReactivityParam;
  combined[region.length + 1] = grammarVariationParam;
  combined[region.length + 2] = grammarEvolutionParam;
  combined[region.length + 3] = contrastParam;
  combined[region.length + 4] = videoParam;
  return combined;
}


// ============================================================
// GRAMATICA CORPORAL
// Vocabulario conceptual: S=escala, T=tinte, D=dispersion,
// M=estela, E=evaporacion, N=ruido, A=atraccion, R=repulsion,
// W=onda, C=contraste. En vez de expandir strings por frame, se
// compilan esas intenciones a modificadores numericos baratos.
// ============================================================
class BodyState {
  float presence = 0;
  float motion = 0;
  float stillness = 1;
  float faceScale = 0;
  float depthRange = 0;
  float centerBias = 0.5;
  PVector center = new PVector(0.5, 0.5, 0);
}

class GrammarState {
  float cellMul = 1;
  float scaleMul = 1;
  float scatterAdd = 0;
  float opacityMul = 1;
  float tintMix = POINTS_TINT_STRENGTH;
  float motionBoost = 0;
  float attract = 0;
  float repel = 0;
  float wave = 0;
  float contrast = 0;
  float quantize = 0;
}

BodyState bodyState = new BodyState();
PVector[] prevMeshForBody = null;


// ============================================================
// VIDEO (panel LIVE) — Processing NUNCA abre la camara. Lee el
// frame compartido que escribe Main.py (ver share_frame() alla).
// ============================================================
PImage camFrame;
String framePath;
boolean camReady = false;

boolean sequenceRecording = false;
int sequenceStartMillis = 0;
int sequenceLastFrameMillis = 0;
int sequenceFrameIndex = 0;
String sequenceFolderPath = "";


// ============================================================
// OBJETOS GLOBALES — un solo canvas (LIVE) + menu lateral a la derecha.
// ============================================================
OscP5 osc;
int liveW;                   // ancho del canvas LIVE (todo menos el menu)
int menuX;                   // borde izquierdo del menu (= liveW)
PGraphics pgLive;            // canvas LIVE: video real + efecto encima
PGraphics pgEffectPointsFace; // buffer de la capa Rostro (PUNTOS), recortado a la silueta de la cara
PGraphics pgEffectPointsBg;   // buffer de la capa Fondo (PUNTOS), cubre todo el panel
PGraphics pgFaceMask;         // silueta binaria de la cara en vivo (se recalcula cada frame)
PGraphics pgFaceFresh;        // SOLO los puntos de este frame, ya recortados a la silueta


// ============================================================
// MENU — columna fija a la derecha del canvas LIVE.
// ============================================================
float regionBtnGap = 8;
float menuContentX;          // = menuX + MENU_PAD
float menuTrackW;            // = MENU_W - 2*MENU_PAD (ancho util para botones/sliders)
float menuModeBtnY;          // y del selector de modo gramatical
float menuColorBtnY;         // y del selector de color/paleta
float menuRegionBtnY;        // y del sub-tab Rostro/Fondo
float menuSlidersTopY;       // y de la primera fila de slider
float menuActionBtnY;        // y de "Emerger"
float menuCaptureBtnY;       // y de "Capturar"
float menuSequenceBtnY;      // y de "GIF 3s"
int draggingSliderIndex = -1;   // -1 = ningun slider siendo arrastrado


// ============================================================
// SETTINGS / SETUP
// ============================================================
void settings() {
  if (USE_FULLSCREEN) fullScreen(P2D);
  else size(WINDOW_W, WINDOW_H, P2D);
}

void setup() {
  colorMode(RGB, 255);

  liveW = width - MENU_W;
  menuX = liveW;

  pgLive             = createGraphics(liveW, height, P2D);
  pgEffectPointsFace = createGraphics(liveW, height, P2D);
  pgEffectPointsBg   = createGraphics(liveW, height, P2D);
  pgFaceFresh        = createGraphics(liveW, height, P2D);
  pgFaceMask         = createGraphics(liveW, height, P2D);

  framePath = sketchPath(FRAME_SHARE_PATH);
  layoutMenu();

  // /face/mesh son ~7 KB por frame (468 puntos x,y,z). El buffer por
  // defecto de oscP5 (~1536 bytes) trunca ese paquete y revienta con
  // ArrayIndexOutOfBoundsException al parsearlo — hay que agrandarlo.
  OscProperties oscProps = new OscProperties();
  oscProps.setListeningPort(OSC_PORT);
  oscProps.setDatagramSize(65535);
  osc = new OscP5(this, oscProps);
  println("[OSC] Escuchando en puerto " + OSC_PORT);

  println("[Sketch] Listo. " + width + "x" + height + " — LIVE + menu de PUNTOS.");
}

// ============================================================
// Lee el .jpg que escribe Main.py (share_frame()). Escritura
// atomica del lado de Python (tmp + rename) => nunca deberia
// llegar un archivo a medio escribir; loadImage() que falle
// puntualmente simplemente conserva el ultimo camFrame valido.
// ============================================================
void updateCameraFrame() {
  File f = new File(framePath);
  if (!f.exists()) return;

  PImage img = loadImage(framePath);
  if (img != null && img.width > 0) {
    camFrame = img;
    camReady = true;
  }
}

void layoutMenu() {
  menuContentX = menuX + MENU_PAD;
  menuTrackW = MENU_W - 2 * MENU_PAD;

  menuModeBtnY = 30;
  menuColorBtnY = menuModeBtnY + MENU_MODE_H + MENU_SUBTAB_GAP;
  menuRegionBtnY = menuColorBtnY + MENU_MODE_H + MENU_SUBTAB_GAP;
  menuSlidersTopY = menuRegionBtnY + MENU_SUBTAB_H + MENU_SUBTAB_TO_SLIDERS_GAP;

  int rows = activeParams().length;   // parametros de region + controles compositivos
  menuActionBtnY = menuSlidersTopY + rows * MENU_ROW_H + 20;
  menuCaptureBtnY = menuActionBtnY + MENU_BTN_H + 8;
  menuSequenceBtnY = menuCaptureBtnY + MENU_BTN_H + 8;
}


// ============================================================
// DRAW
// ============================================================
void draw() {
  PVector[] pts = meshLive;   // copia de la referencia (volatile) para este frame
  boolean detected = faceDetected;
  boolean canRender = (pts != null && detected && camReady);

  frameRate(fpsParam.value);   // ajuste de FPS en vivo (afecta todo el sketch)
  updateCameraFrame();
  updateBodyState(pts, canRender);

  renderPuntosEffect(pts, canRender);
  drawLivePanel(detected);
  updateSequenceCapture();

  background(0);
  image(pgLive, 0, 0);
  drawMenu();
  drawHUD(detected);
}


// ============================================================
// EFECTO PUNTOS — Fondo se dibuja directo en su buffer persistente
// (con estela via applyMotionFade). Rostro se dibuja fresco cada frame
// en pgFaceFresh y se recorta a la silueta REAL de la cara (pgFaceMask)
// ANTES de componerlo sobre pgEffectPointsFace (el acumulador con
// estela) -- asi Motion puede seguir mostrando "fantasmas" de
// posiciones anteriores sin que la mascara de la posicion ACTUAL se
// los recorte.
// ============================================================
void renderPuntosEffect(PVector[] pts, boolean canRender) {
  if (canRender) updateFaceMask(pts);
  GrammarState bgGrammar = compileGrammar(1);
  GrammarState faceGrammar = compileGrammar(0);

  pgEffectPointsBg.beginDraw();
  applyMotionFade(pgEffectPointsBg, constrain(pointsParamsBg[PP_MOTION].value + bgGrammar.motionBoost, 0, 1));
  if (canRender) renderBackgroundLayer(pgEffectPointsBg, pts);
  pgEffectPointsBg.endDraw();

  pgFaceFresh.beginDraw();
  pgFaceFresh.clear();
  if (canRender) renderFaceLayer(pgFaceFresh, pts);
  pgFaceFresh.endDraw();
  if (canRender) pgFaceFresh.mask(pgFaceMask);

  pgEffectPointsFace.beginDraw();
  applyMotionFade(pgEffectPointsFace, constrain(pointsParamsFace[PP_MOTION].value + faceGrammar.motionBoost, 0, 1));
  if (canRender) pgEffectPointsFace.image(pgFaceFresh, 0, 0);
  pgEffectPointsFace.endDraw();
}


// ============================================================
// MASCARA DE ROSTRO — silueta binaria de la cara en vivo: rellena los
// triangulos reales de la malla (MeshFaces.pde) proyectados a la pose
// EN VIVO, blanco sobre negro. No hay reveal gradual (no hay pincel):
// es siempre la silueta completa de la cara detectada este frame.
// ============================================================
void updateFaceMask(PVector[] pts) {
  pgFaceMask.beginDraw();
  pgFaceMask.background(0);
  pgFaceMask.noStroke();
  pgFaceMask.fill(255);
  for (int[] f : MESH_FACES) {
    PVector a = pts[f[0]], b = pts[f[1]], c = pts[f[2]];
    pgFaceMask.triangle(
      (1.0 - a.x) * pgFaceMask.width, a.y * pgFaceMask.height,
      (1.0 - b.x) * pgFaceMask.width, b.y * pgFaceMask.height,
      (1.0 - c.x) * pgFaceMask.width, c.y * pgFaceMask.height
    );
  }
  pgFaceMask.endDraw();
}


// ============================================================
// MOTION (PUNTOS) — estela que sigue el movimiento. En vez de limpiar
// el buffer entero cada frame, decae el alpha de lo ya dibujado un
// factor <1 y se dibuja lo nuevo encima; sin buffers extra ni
// ping-pong, se opera directo sobre pixels[] del mismo buffer.
// ============================================================
void applyMotionFade(PGraphics pg, float motion) {
  if (motion <= 0.001) { pg.clear(); return; }   // Motion=0: sin estela

  float fade = motion * MOTION_FADE_MAX;
  pg.loadPixels();
  for (int i = 0; i < pg.pixels.length; i++) {
    int px = pg.pixels[i];
    int a = (px >>> 24) & 0xFF;
    if (a == 0) continue;
    pg.pixels[i] = ((int)(a * fade) << 24) | (px & 0x00FFFFFF);
  }
  pg.updatePixels();
}

void updateBodyState(PVector[] pts, boolean canRender) {
  if (!canRender) {
    bodyState.presence *= BODY_DECAY;
    bodyState.motion *= BODY_DECAY;
    bodyState.faceScale *= BODY_DECAY;
    bodyState.depthRange *= BODY_DECAY;
    bodyState.stillness = lerp(bodyState.stillness, 1, BODY_SMOOTH);
    prevMeshForBody = null;
    return;
  }

  float minX = 1, minY = 1, minZ = Float.MAX_VALUE;
  float maxX = 0, maxY = 0, maxZ = -Float.MAX_VALUE;
  PVector center = new PVector();
  float motionSum = 0;

  for (int i = 0; i < pts.length; i++) {
    PVector p = pts[i];
    minX = min(minX, p.x); maxX = max(maxX, p.x);
    minY = min(minY, p.y); maxY = max(maxY, p.y);
    minZ = min(minZ, p.z); maxZ = max(maxZ, p.z);
    center.add(p);
    if (prevMeshForBody != null && prevMeshForBody.length == pts.length) {
      motionSum += dist(p.x, p.y, p.z, prevMeshForBody[i].x, prevMeshForBody[i].y, prevMeshForBody[i].z);
    }
  }

  center.div(max(1, pts.length));
  float rawMotion = (prevMeshForBody == null) ? 0 : constrain((motionSum / pts.length) * 42, 0, 1);
  float rawScale = constrain(sqrt(max(0, (maxX - minX) * (maxY - minY))) * 2.2, 0, 1);
  float rawDepth = constrain((maxZ - minZ) * 12, 0, 1);
  float rawCenterBias = 1.0 - constrain(dist(center.x, center.y, 0.5, 0.5) * 2.0, 0, 1);

  bodyState.presence = lerp(bodyState.presence, 1, BODY_SMOOTH);
  bodyState.motion = lerp(bodyState.motion, rawMotion, BODY_SMOOTH);
  bodyState.stillness = lerp(bodyState.stillness, 1.0 - rawMotion, BODY_SMOOTH);
  bodyState.faceScale = lerp(bodyState.faceScale, rawScale, BODY_SMOOTH);
  bodyState.depthRange = lerp(bodyState.depthRange, rawDepth, BODY_SMOOTH);
  bodyState.centerBias = lerp(bodyState.centerBias, rawCenterBias, BODY_SMOOTH);
  bodyState.center.lerp(center, BODY_SMOOTH);

  prevMeshForBody = new PVector[pts.length];
  for (int i = 0; i < pts.length; i++) prevMeshForBody[i] = pts[i].copy();
}

GrammarState compileGrammar(int regionId) {
  GrammarState g = new GrammarState();
  float r = grammarReactivityParam.value;
  float v = grammarVariationParam.value;
  float e = grammarEvolutionParam.value;
  float presence = bodyState.presence;
  float motion = bodyState.motion * r;
  float stillness = bodyState.stillness * r;
  float scale = bodyState.faceScale * r;
  float depth = bodyState.depthRange * r;
  float centered = bodyState.centerBias * r;
  boolean faceRegion = regionId == 0;

  if (grammarModeIndex == 0) {          // Calma: definicion fina, respiracion lenta
    g.cellMul = 1.0 - 0.18 * stillness;
    g.scaleMul = 1.0 + 0.25 * stillness + 0.10 * scale;
    g.scatterAdd = 2.0 * motion + 3.0 * v;
    g.opacityMul = 0.85 + 0.25 * centered;
    g.tintMix = POINTS_TINT_STRENGTH + 0.20 * depth;
    g.wave = 0.20 * e;
  } else if (grammarModeIndex == 1) {   // Pulso: ondas temporales y respiracion visual
    g.cellMul = 1.0 + 0.12 * sin(millis() * 0.004);
    g.scaleMul = 1.0 + 0.45 * scale + 0.25 * sin(millis() * 0.006);
    g.scatterAdd = 5.0 * motion + 4.0 * v;
    g.opacityMul = 0.75 + 0.35 * presence;
    g.tintMix = POINTS_TINT_STRENGTH + 0.18 * centered;
    g.wave = 0.55 * e + 0.25 * presence;
  } else if (grammarModeIndex == 2) {   // Eco: estela, evaporacion y memoria del movimiento
    g.cellMul = 1.0 + 0.18 * motion;
    g.scaleMul = 0.9 + 0.35 * motion + 0.15 * depth;
    g.scatterAdd = 6.0 * motion + 5.0 * v;
    g.opacityMul = 0.65 + 0.30 * stillness;
    g.tintMix = POINTS_TINT_STRENGTH + 0.12 * motion;
    g.motionBoost = 0.45 * presence;
    g.wave = 0.35 * e;
  } else if (grammarModeIndex == 3) {   // Ruptura: turbulencia corporal
    g.cellMul = 1.0 + 0.25 * motion;
    g.scaleMul = 0.85 + 0.40 * depth;
    g.scatterAdd = GRAMMAR_MAX_EXTRA_SCATTER * (0.25 * v + 0.75 * motion);
    g.opacityMul = 0.70 + 0.25 * presence;
    g.tintMix = POINTS_TINT_STRENGTH + 0.22 * depth;
    g.repel = 0.70 * motion + 0.20 * v;
    g.contrast = 0.35 * v + 0.25 * motion;
  } else {                              // Presencia: atraccion hacia el rostro y profundidad
    g.cellMul = faceRegion ? 0.85 - 0.12 * centered : 1.10;
    g.scaleMul = 1.0 + 0.35 * scale + (faceRegion ? 0.20 * depth : 0);
    g.scatterAdd = faceRegion ? 2.5 * motion : 5.0 * v;
    g.opacityMul = faceRegion ? 1.0 : 0.75 + 0.20 * presence;
    g.tintMix = POINTS_TINT_STRENGTH + 0.28 * depth;
    g.attract = faceRegion ? 0.45 * centered : 0.18 * presence;
    g.quantize = faceRegion ? 0.10 : 0.25 * v;
  }

  if (!faceRegion) {
    g.scaleMul *= 0.92 + 0.18 * motion;
    g.scatterAdd += 3.0 * v + 2.5 * e;
    g.wave += 0.15 * e;
  }

  // Capa comun: una sola nube que respira con el cuerpo. La quietud
  // concentra y afila; el movimiento expande, deja memoria y rompe.
  g.cellMul *= 1.0 - 0.14 * stillness + 0.10 * motion;
  g.scaleMul *= 1.0 + 0.18 * scale + 0.10 * depth;
  g.scatterAdd += GRAMMAR_MAX_EXTRA_SCATTER * 0.35 * motion;
  g.motionBoost += 0.28 * motion;
  g.attract += faceRegion ? 0.16 * centered * stillness : 0.06 * presence;
  g.repel += 0.12 * motion;
  g.contrast += 0.28 * stillness + 0.12 * depth;

  return g;
}

float grammarNoise(float x, float y, float salt) {
  float seed = grammarSeedParam.value * 0.0137;
  float t = frameCount * 0.015 * grammarEvolutionParam.value;
  return noise(x * 0.012 + seed + salt, y * 0.012 - seed, t + salt);
}

color applyGrammarColor(color c, color tint, GrammarState g, float depthT, float n) {
  color base = resolveColorBase(c, depthT, n);
  color mixed = lerpColor(base, tint, constrain((g.tintMix + 0.12 * n) * 0.18, 0, 0.28));
  float totalContrast = constrain(g.contrast + contrastParam.value * 1.25, 0, 2.2);

  float cr = red(mixed), cg = green(mixed), cb = blue(mixed);
  cr = constrain(128 + (cr - 128) * (1 + totalContrast), 0, 255);
  cg = constrain(128 + (cg - 128) * (1 + totalContrast), 0, 255);
  cb = constrain(128 + (cb - 128) * (1 + totalContrast), 0, 255);
  return color(cr, cg, cb);
}

color resolveColorBase(color camColor, float depthT, float n) {
  float mono = brightness(camColor);
  mono = lerp(mono, 255, depthT * 0.55 + bodyState.stillness * 0.20);

  if (colorModeIndex == COLOR_CAMERA) {
    return lerpColor(color(mono), camColor, 0.85);
  }
  if (colorModeIndex == COLOR_WHITE) {
    return color(mono);
  }
  if (colorModeIndex == COLOR_BLUE) {
    return color(mono * 0.35, mono * 0.58, mono);
  }
  if (colorModeIndex == COLOR_AMBER) {
    return color(mono, mono * 0.68, mono * 0.25);
  }
  if (colorModeIndex == COLOR_NEON) {
    color a = color(30, 90, 255);
    color b = color(255, 40, 180);
    color c = color(120, 255, 230);
    return lerpColor(lerpColor(a, b, n), c, depthT * 0.65);
  }
  if (colorModeIndex == COLOR_ICE) {
    return lerpColor(color(190, 235, 255), color(255), depthT);
  }
  if (colorModeIndex == COLOR_FIRE) {
    return lerpColor(color(255, 65, 25), color(255, 230, 130), depthT);
  }
  return lerpColor(color(45), color(255), constrain(depthT * 0.75 + n * 0.25, 0, 1));
}

// ============================================================
// EFECTO: PUNTOS (nube de puntos / pixelacion generativa)
// Nucleo compartido por las dos capas (Rostro/Fondo): recorre un
// bounding box dado, celda por celda: color real muestreado de la
// camara, tamano de punto segun brillo de esa celda, y un tinte
// calido/frio segun la profundidad real (z de MediaPipe) del punto de
// referencia (tintRefs) mas cercano -- asi tanto el color como la
// "profundidad" reaccionan a la captura real, no son un patron generico.
// ============================================================
void renderPointsGrid(PGraphics pg, FloatParam[] params, ArrayList<PVector> tintRefs, int regionId,
                       float minX, float minY, float maxX, float maxY) {
  if (tintRefs.isEmpty()) return;
  GrammarState grammar = compileGrammar(regionId);

  // Parametros en vivo -- se leen una vez por frame, no por celda.
  // Densidad 0..1 se mapea INVERSO a tamano de celda (mas denso = celda
  // mas chica = mas puntos), asi el slider se siente "mas a la derecha
  // = mas denso" en vez de al reves.
  float cell    = max(3, lerp(POINTS_CELL_MAX, POINTS_CELL_MIN, params[PP_DENSITY].value) * grammar.cellMul);
  float scale   = params[PP_SCALE].value * grammar.scaleMul;
  float scatter = params[PP_SCATTER].value * cell + grammar.scatterAdd;   // jitter en px, proporcional a la celda
  float opacity = constrain(params[PP_OPACITY].value * grammar.opacityMul, 0, 1);

  float minZ = Float.MAX_VALUE, maxZ = -Float.MAX_VALUE;
  for (PVector p : tintRefs) { minZ = min(minZ, p.z); maxZ = max(maxZ, p.z); }
  float zSpan = max(1e-5, maxZ - minZ);

  camFrame.loadPixels();
  pg.noStroke();

  for (float gy = minY; gy < maxY; gy += cell) {
    for (float gx = minX; gx < maxX; gx += cell) {
      // (1 - gx/w) deshace el espejado para leer el pixel crudo correcto
      int camX = constrain(int((1.0 - gx / pg.width) * camFrame.width), 0, camFrame.width - 1);
      int camY = constrain(int((gy / pg.height) * camFrame.height), 0, camFrame.height - 1);
      color camColor = camFrame.pixels[camY * camFrame.width + camX];

      // profundidad: z real del punto de referencia mas cercano a esta celda
      float bestD2 = Float.MAX_VALUE;
      float nearestZ = (minZ + maxZ) * 0.5;
      for (PVector p : tintRefs) {
        float dx = p.x - gx, dy = p.y - gy;
        float d2 = dx * dx + dy * dy;
        if (d2 < bestD2) { bestD2 = d2; nearestZ = p.z; }
      }
      float depthT = constrain((nearestZ - minZ) / zSpan, 0, 1);   // 0=lejos .. 1=cerca

      float bright = brightness(camColor) / 255.0;
      float n = grammarNoise(gx, gy, regionId * 11.0);
      float wave = sin((gx + gy) * 0.025 + millis() * 0.006 * grammarEvolutionParam.value);
      float dotSize = lerp(POINTS_MIN_SIZE, POINTS_MAX_SIZE, bright) * scale;
      dotSize *= lerp(0.65, 1.45, depthT);
      dotSize *= lerp(0.85, 1.20, bodyState.stillness);
      dotSize *= 1.0 + grammar.wave * wave * 0.45 + grammarVariationParam.value * (n - 0.5) * 0.35;
      dotSize = max(1.0, dotSize);

      color depthTint = lerpColor(POINTS_TINT_FAR, POINTS_TINT_NEAR, depthT);
      color finalColor = applyGrammarColor(camColor, depthTint, grammar, depthT, n);

      float angle = n * TWO_PI * 2.0 + millis() * 0.001 * grammarEvolutionParam.value;
      float jitter = scatter * (0.35 + 0.65 * n);
      float jx = scatter > 0 ? cos(angle) * jitter : 0;
      float jy = scatter > 0 ? sin(angle) * jitter : 0;

      float px = gx + cell * 0.5 + jx;
      float py = gy + cell * 0.5 + jy;
      float cx = (1.0 - bodyState.center.x) * pg.width;
      float cy = bodyState.center.y * pg.height;
      float dx = cx - px;
      float dy = cy - py;
      float d = max(1, sqrt(dx * dx + dy * dy));
      px += (dx / d) * grammar.attract * cell * 0.9;
      py += (dy / d) * grammar.attract * cell * 0.9;
      px -= (dx / d) * grammar.repel * cell * (0.6 + n);
      py -= (dy / d) * grammar.repel * cell * (0.6 + n);

      if (grammar.quantize > 0.001) {
        float q = lerp(1, cell * 0.65, grammar.quantize);
        px = round(px / q) * q;
        py = round(py / q) * q;
      }

      float depthAlpha = lerp(0.35, 1.15, depthT);
      float motionAlpha = lerp(1.10, 0.75, bodyState.motion);
      pg.fill(red(finalColor), green(finalColor), blue(finalColor), constrain(opacity * depthAlpha * motionAlpha, 0, 1) * 255);
      pg.ellipse(px, py, dotSize, dotSize);
    }
  }
}

// Capa Rostro: la grilla se acota al bounding box de la cara en vivo
// (todos los landmarks, no hace falta decimar) por eficiencia; la
// precision del recorte real la aporta pgFaceMask (updateFaceMask()),
// no esta funcion. Vertices en espacio-pantalla (x,y) con su
// profundidad real en .z -- reutilizar PVector.z para guardar el
// landmark z es un atajo deliberado (evita una clase nueva solo para
// esto).
void renderFaceLayer(PGraphics pg, PVector[] pts) {
  ArrayList<PVector> refs = new ArrayList<PVector>();
  float minX = pg.width, minY = pg.height, maxX = 0, maxY = 0;

  for (int i = 0; i < pts.length; i++) {
    float sx = (1.0 - pts[i].x) * pg.width;
    float sy = pts[i].y * pg.height;
    refs.add(new PVector(sx, sy, pts[i].z));
    minX = min(minX, sx); maxX = max(maxX, sx);
    minY = min(minY, sy); maxY = max(maxY, sy);
  }

  minX = max(0, minX - POINTS_MARGIN);
  minY = max(0, minY - POINTS_MARGIN);
  maxX = min(pg.width,  maxX + POINTS_MARGIN);
  maxY = min(pg.height, maxY + POINTS_MARGIN);

  renderPointsGrid(pg, pointsParamsFace, refs, 0, minX, minY, maxX, maxY);
}

// Capa Fondo: cubre TODO el panel. Referencia de profundidad = todos los
// landmarks en vivo, decimados (POINTS_BG_TINT_STEP) para no escanear
// 468 puntos por celda en un canvas completo.
void renderBackgroundLayer(PGraphics pg, PVector[] pts) {
  ArrayList<PVector> refs = new ArrayList<PVector>();
  for (int i = 0; i < pts.length; i += POINTS_BG_TINT_STEP) {
    float sx = (1.0 - pts[i].x) * pg.width;
    float sy = pts[i].y * pg.height;
    refs.add(new PVector(sx, sy, pts[i].z));
  }
  renderPointsGrid(pg, pointsParamsBg, refs, 1, 0, 0, pg.width, pg.height);
}


// ============================================================
// CANVAS LIVE
// Video real de la camara + Fondo (sin mascara) + Rostro (recortado a
// la silueta de la cara) compuestos encima.
// ============================================================
void drawLivePanel(boolean detected) {
  pgLive.beginDraw();
  pgLive.background(0);

  if (camReady) {
    pgLive.pushMatrix();
      pgLive.translate(pgLive.width, 0);
      pgLive.scale(-1, 1);
      pgLive.tint(255, videoParam.value * 255);
      pgLive.image(camFrame, 0, 0, pgLive.width, pgLive.height);
      pgLive.noTint();
    pgLive.popMatrix();
  } else {
    pgLive.fill(220, 60, 60);
    pgLive.textAlign(CENTER, CENTER);
    pgLive.textSize(13);
    pgLive.text("Esperando frame_share/latest.jpg (corre Main.py)",
                pgLive.width * 0.5, pgLive.height * 0.5);
  }

  pgLive.image(pgEffectPointsBg, 0, 0);     // Fondo, sin mascara, cubre todo el panel
  pgLive.image(pgEffectPointsFace, 0, 0);   // Rostro, recortado a la silueta de la cara

  if (meshLive == null || !detected) {
    drawNoFaceMsg(pgLive);
  }

  pgLive.endDraw();
}

// ============================================================
// MENU — columna fija a la derecha del canvas LIVE.
// ============================================================
void drawMenu() {
  noStroke();
  fill(20, 20, 25);   // opaco: es una columna propia, no un panel flotando sobre otra cosa
  rect(menuX, 0, MENU_W, height);
  stroke(255, 30);
  strokeWeight(1);
  line(menuX, 0, menuX, height);

  fill(230);
  textAlign(CENTER, TOP);
  textSize(13);
  text("NUBE DE PUNTOS", menuX + MENU_W * 0.5, 8);

  noStroke();
  fill(45, 60, 70);
  rect(menuContentX, menuModeBtnY, menuTrackW, MENU_MODE_H, 6);
  fill(230);
  textAlign(CENTER, CENTER);
  textSize(11);
  text("Modo: " + GRAMMAR_MODES[grammarModeIndex], menuContentX + menuTrackW * 0.5, menuModeBtnY + MENU_MODE_H * 0.5);

  noStroke();
  fill(54, 52, 64);
  rect(menuContentX, menuColorBtnY, menuTrackW, MENU_MODE_H, 6);
  fill(235);
  textAlign(CENTER, CENTER);
  textSize(11);
  text("Color: " + COLOR_MODES[colorModeIndex], menuContentX + menuTrackW * 0.5, menuColorBtnY + MENU_MODE_H * 0.5);

  // Sub-tab Rostro/Fondo
  float subBtnW = (menuTrackW - regionBtnGap) * 0.5;
  for (int i = 0; i < POINTS_REGIONS.length; i++) {
    float x = menuContentX + i * (subBtnW + regionBtnGap);
    boolean active = (i == pointsRegion);
    noStroke();
    fill(active ? color(90, 200, 220) : color(55, 55, 62));
    rect(x, menuRegionBtnY, subBtnW, MENU_SUBTAB_H, 6);
    fill(active ? color(10, 30, 35) : color(220));
    textAlign(CENTER, CENTER);
    textSize(11);
    text(POINTS_REGIONS[i], x + subBtnW * 0.5, menuRegionBtnY + MENU_SUBTAB_H * 0.5);
  }

  // Sliders del tab activo
  FloatParam[] params = activeParams();
  for (int i = 0; i < params.length; i++) {
    drawMenuSlider(params[i], menuSlidersTopY + i * MENU_ROW_H);
  }

  // Emerger: genera una configuracion curada nueva del sistema
  noStroke();
  fill(60, 70, 48);
  rect(menuContentX, menuActionBtnY, menuTrackW, MENU_BTN_H, 5);
  fill(230);
  textAlign(CENTER, CENTER);
  textSize(12);
  text("Emerger", menuContentX + menuTrackW * 0.5, menuActionBtnY + MENU_BTN_H * 0.5);

  noStroke();
  fill(48, 58, 78);
  rect(menuContentX, menuCaptureBtnY, menuTrackW, MENU_BTN_H, 5);
  fill(230);
  textAlign(CENTER, CENTER);
  textSize(12);
  text("Capturar", menuContentX + menuTrackW * 0.5, menuCaptureBtnY + MENU_BTN_H * 0.5);

  noStroke();
  fill(sequenceRecording ? color(130, 40, 45) : color(70, 48, 60));
  rect(menuContentX, menuSequenceBtnY, menuTrackW, MENU_BTN_H, 5);
  fill(230);
  textAlign(CENTER, CENTER);
  textSize(12);
  text(sequenceRecording ? "Grabando..." : "GIF 3s", menuContentX + menuTrackW * 0.5, menuSequenceBtnY + MENU_BTN_H * 0.5);
}

// Fila de slider: etiqueta + valor arriba, track abajo -- con la columna
// completa para si sola, hay espacio de sobra para dos lineas por fila
// en vez de apretar todo en una sola (como forzaba la vieja toolbar).
void drawMenuSlider(FloatParam p, float rowTopY) {
  fill(220);
  textAlign(LEFT, TOP);
  textSize(12);
  text(p.label, menuContentX, rowTopY);

  fill(180);
  textAlign(RIGHT, TOP);
  textSize(12);
  text(nf(p.value, 1, 2), menuContentX + menuTrackW, rowTopY);

  float trackY = rowTopY + MENU_TRACK_OFFSET_Y;
  noStroke();
  fill(70, 70, 78);
  rect(menuContentX, trackY, menuTrackW, 6, 3);

  float hx = menuContentX + p.norm() * menuTrackW;
  fill(120, 210, 230);
  ellipse(hx, trackY + 3, 16, 16);
}

// ============================================================
// Hit-test de sliders: se revisa ANTES que los botones del menu
// (mousePressed()) para que arrastrar un handle nunca se confunda con
// un click de boton.
// ============================================================
int hitTestSlider(float mx, float my) {
  FloatParam[] params = activeParams();
  for (int i = 0; i < params.length; i++) {
    float trackY = menuSlidersTopY + i * MENU_ROW_H + MENU_TRACK_OFFSET_Y + 3;
    if (mx >= menuContentX - 10 && mx <= menuContentX + menuTrackW + 10
        && my >= trackY - 14 && my <= trackY + 14) {
      return i;
    }
  }
  return -1;
}

void setSliderFromMouse(int idx, float mx) {
  FloatParam[] params = activeParams();
  if (idx < 0 || idx >= params.length) return;
  float n = (mx - menuContentX) / menuTrackW;
  params[idx].setFromNorm(n);
}

float rr(float a, float b) {
  return random(a, b);
}

void randomizeRegion(FloatParam[] params, float densityA, float densityB,
                     float scaleA, float scaleB, float scatterA, float scatterB,
                     float opacityA, float opacityB, float motionA, float motionB) {
  params[PP_DENSITY].value = rr(densityA, densityB);
  params[PP_SCALE].value = rr(scaleA, scaleB);
  params[PP_SCATTER].value = rr(scatterA, scatterB);
  params[PP_OPACITY].value = rr(opacityA, opacityB);
  params[PP_MOTION].value = rr(motionA, motionB);
}

void emergePreset() {
  int profile = int(random(5));
  grammarSeedParam.value = random(999);

  if (profile == 0) {          // Cristal: nitido, denso, casi monocromo
    grammarModeIndex = 0;
    colorModeIndex = random(1) < 0.55 ? COLOR_WHITE : COLOR_ICE;
    randomizeRegion(pointsParamsFace, 0.70, 0.95, 0.85, 1.55, 0.00, 0.18, 0.75, 1.00, 0.00, 0.22);
    randomizeRegion(pointsParamsBg,   0.45, 0.75, 0.45, 1.05, 0.00, 0.22, 0.18, 0.45, 0.00, 0.20);
    grammarReactivityParam.value = rr(0.25, 0.55);
    grammarVariationParam.value = rr(0.05, 0.28);
    grammarEvolutionParam.value = rr(0.04, 0.22);
    contrastParam.value = rr(0.72, 1.00);
    videoParam.value = rr(0.00, 0.12);
  } else if (profile == 1) {   // Niebla: baja opacidad, mucha memoria
    grammarModeIndex = 2;
    colorModeIndex = random(1) < 0.60 ? COLOR_GRAPHITE : COLOR_ICE;
    randomizeRegion(pointsParamsFace, 0.45, 0.78, 0.55, 1.25, 0.12, 0.42, 0.38, 0.70, 0.45, 0.85);
    randomizeRegion(pointsParamsBg,   0.35, 0.68, 0.40, 0.95, 0.15, 0.48, 0.16, 0.42, 0.50, 0.90);
    grammarReactivityParam.value = rr(0.45, 0.80);
    grammarVariationParam.value = rr(0.20, 0.55);
    grammarEvolutionParam.value = rr(0.20, 0.55);
    contrastParam.value = rr(0.45, 0.78);
    videoParam.value = rr(0.00, 0.18);
  } else if (profile == 2) {   // Ruptura: movimiento, grano y expansion
    grammarModeIndex = 3;
    colorModeIndex = random(1) < 0.45 ? COLOR_WHITE : COLOR_NEON;
    randomizeRegion(pointsParamsFace, 0.40, 0.82, 0.85, 2.20, 0.35, 0.82, 0.62, 1.00, 0.18, 0.62);
    randomizeRegion(pointsParamsBg,   0.30, 0.65, 0.55, 1.55, 0.42, 0.90, 0.22, 0.62, 0.20, 0.70);
    grammarReactivityParam.value = rr(0.70, 1.00);
    grammarVariationParam.value = rr(0.55, 0.92);
    grammarEvolutionParam.value = rr(0.22, 0.70);
    contrastParam.value = rr(0.62, 1.00);
    videoParam.value = rr(0.00, 0.20);
  } else if (profile == 3) {   // Pulso: respiracion luminosa
    grammarModeIndex = 1;
    colorModeIndex = random(1) < 0.40 ? COLOR_CAMERA : COLOR_AMBER;
    randomizeRegion(pointsParamsFace, 0.55, 0.88, 0.90, 1.90, 0.05, 0.35, 0.65, 1.00, 0.05, 0.42);
    randomizeRegion(pointsParamsBg,   0.38, 0.72, 0.45, 1.25, 0.08, 0.45, 0.18, 0.55, 0.08, 0.45);
    grammarReactivityParam.value = rr(0.45, 0.82);
    grammarVariationParam.value = rr(0.18, 0.48);
    grammarEvolutionParam.value = rr(0.35, 0.78);
    contrastParam.value = rr(0.50, 0.88);
    videoParam.value = rr(0.06, 0.30);
  } else {                    // Espectro: presencia y profundidad cromatica
    grammarModeIndex = 4;
    colorModeIndex = random(1) < 0.50 ? COLOR_BLUE : COLOR_FIRE;
    randomizeRegion(pointsParamsFace, 0.62, 0.95, 0.75, 1.75, 0.02, 0.30, 0.72, 1.00, 0.08, 0.45);
    randomizeRegion(pointsParamsBg,   0.42, 0.78, 0.50, 1.20, 0.08, 0.42, 0.20, 0.58, 0.12, 0.55);
    grammarReactivityParam.value = rr(0.50, 0.90);
    grammarVariationParam.value = rr(0.18, 0.62);
    grammarEvolutionParam.value = rr(0.12, 0.52);
    contrastParam.value = rr(0.58, 0.95);
    videoParam.value = rr(0.00, 0.22);
  }

  flushMotionTrails();
  println("[Emerger] Perfil " + profile + " | Modo " + GRAMMAR_MODES[grammarModeIndex] + " | Color " + COLOR_MODES[colorModeIndex]);
}

void captureLiveFrame() {
  File dir = new File(sketchPath("../capturas"));
  if (!dir.exists()) dir.mkdirs();
  String stamp = nf(year(), 4) + nf(month(), 2) + nf(day(), 2) + "_"
               + nf(hour(), 2) + nf(minute(), 2) + nf(second(), 2);
  String path = new File(dir, "nube_" + stamp + ".png").getAbsolutePath();
  pgLive.save(path);
  println("[Captura] " + path);
}

void startSequenceCapture() {
  if (sequenceRecording) return;

  File root = new File(sketchPath("../capturas"));
  if (!root.exists()) root.mkdirs();
  String stamp = nf(year(), 4) + nf(month(), 2) + nf(day(), 2) + "_"
               + nf(hour(), 2) + nf(minute(), 2) + nf(second(), 2);
  File dir = new File(root, "gif_" + stamp);
  dir.mkdirs();

  sequenceFolderPath = dir.getAbsolutePath();
  sequenceRecording = true;
  sequenceStartMillis = millis();
  sequenceLastFrameMillis = -SEQUENCE_FRAME_INTERVAL_MS;
  sequenceFrameIndex = 0;
  println("[GIF] Grabando secuencia en " + sequenceFolderPath);
}

void updateSequenceCapture() {
  if (!sequenceRecording) return;

  int elapsed = millis() - sequenceStartMillis;
  if (elapsed > SEQUENCE_DURATION_MS) {
    sequenceRecording = false;
    println("[GIF] Secuencia lista: " + sequenceFrameIndex + " frames en " + sequenceFolderPath);
    return;
  }

  if (millis() - sequenceLastFrameMillis < SEQUENCE_FRAME_INTERVAL_MS) return;
  String path = sequenceFolderPath + File.separator + "frame_" + nf(sequenceFrameIndex, 4) + ".png";
  pgLive.save(path);
  sequenceFrameIndex++;
  sequenceLastFrameMillis = millis();
}

float sequenceProgress() {
  if (!sequenceRecording) return 0;
  return constrain((millis() - sequenceStartMillis) / float(SEQUENCE_DURATION_MS), 0, 1);
}

boolean isOverMenu(float mx, float my) {
  return mx >= menuX && mx < menuX + MENU_W && my >= 0 && my < height;
}

void handleMenuClick(float mx, float my) {
  if (mx >= menuContentX && mx <= menuContentX + menuTrackW
      && my >= menuModeBtnY && my <= menuModeBtnY + MENU_MODE_H) {
    grammarModeIndex = (grammarModeIndex + 1) % GRAMMAR_MODES.length;
    println("[Gramatica] Modo: " + GRAMMAR_MODES[grammarModeIndex]);
    return;
  }

  if (mx >= menuContentX && mx <= menuContentX + menuTrackW
      && my >= menuColorBtnY && my <= menuColorBtnY + MENU_MODE_H) {
    colorModeIndex = (colorModeIndex + 1) % COLOR_MODES.length;
    println("[Color] " + COLOR_MODES[colorModeIndex]);
    return;
  }

  float subBtnW = (menuTrackW - regionBtnGap) * 0.5;
  for (int i = 0; i < POINTS_REGIONS.length; i++) {
    float x = menuContentX + i * (subBtnW + regionBtnGap);
    if (mx >= x && mx <= x + subBtnW && my >= menuRegionBtnY && my <= menuRegionBtnY + MENU_SUBTAB_H) {
      pointsRegion = i;
      return;
    }
  }

  if (mx >= menuContentX && mx <= menuContentX + menuTrackW
      && my >= menuActionBtnY && my <= menuActionBtnY + MENU_BTN_H) {
    emergePreset();
    return;
  }

  if (mx >= menuContentX && mx <= menuContentX + menuTrackW
      && my >= menuCaptureBtnY && my <= menuCaptureBtnY + MENU_BTN_H) {
    captureLiveFrame();
    return;
  }

  if (mx >= menuContentX && mx <= menuContentX + menuTrackW
      && my >= menuSequenceBtnY && my <= menuSequenceBtnY + MENU_BTN_H) {
    startSequenceCapture();
  }
}

// Vacia de golpe la estela acumulada por Motion en ambas capas (Rostro
// y Fondo), sin esperar a que se desvanezca sola.
void flushMotionTrails() {
  pgEffectPointsFace.beginDraw();
  pgEffectPointsFace.clear();
  pgEffectPointsFace.endDraw();
  pgEffectPointsBg.beginDraw();
  pgEffectPointsBg.clear();
  pgEffectPointsBg.endDraw();
  println("[Puntos] Estela vaciada.");
}


// ============================================================
// HUD
// ============================================================
void drawHUD(boolean detected) {
  fill(230);
  textSize(11);
  textAlign(LEFT, TOP);
  text("LIVE - nube de puntos / " + GRAMMAR_MODES[grammarModeIndex], 12, 10);
  text("mov " + nf(bodyState.motion, 1, 2) + "  escala " + nf(bodyState.faceScale, 1, 2), 12, 24);
  if (sequenceRecording) {
    fill(255, 70, 80);
    text("REC " + nf(sequenceProgress() * SEQUENCE_DURATION_MS / 1000.0, 1, 1) + "s", 12, 38);
  }

  boolean oscActive = millis() - lastOscMillis < OSC_TIMEOUT_MS;
  noStroke();
  fill(detected ? color(80, 220, 100) : (oscActive ? color(220, 180, 60) : color(180, 60, 60)));
  ellipse(width - 14, 14, 8, 8);
}

void drawNoFaceMsg(PGraphics pg) {
  pg.fill(220, 60, 60, 200);
  pg.textSize(13);
  pg.textAlign(CENTER, CENTER);
  pg.text("SIN ROSTRO DETECTADO", pg.width * 0.5, pg.height * 0.5);
}


// ============================================================
// RECEPTOR OSC
// ============================================================
void oscEvent(OscMessage msg) {
  lastOscMillis = millis();
  String a = msg.addrPattern();

  if (a.equals("/tracker/heartbeat")) return;

  if (a.equals("/face/detected")) {
    faceDetected = msg.get(0).intValue() == 1;
    return;
  }

  if (a.equals("/face/mesh")) {
    if (msg.typetag().length() < MESH_LANDMARK_COUNT * 3) return;   // paquete incompleto, descartar
    PVector[] pts = new PVector[MESH_LANDMARK_COUNT];
    for (int i = 0; i < MESH_LANDMARK_COUNT; i++) {
      float x = msg.get(i * 3    ).floatValue();
      float y = msg.get(i * 3 + 1).floatValue();
      float z = msg.get(i * 3 + 2).floatValue();
      pts[i] = new PVector(x, y, z);
    }
    meshLive = pts;   // reasignacion atomica de la referencia volatile
  }
}


// ============================================================
// MOUSE — sin interaccion en el canvas LIVE; todo pasa por el menu.
// El hit-test de sliders va ANTES que el resto del menu para que
// arrastrar un handle no se confunda con un click de boton.
// ============================================================
void mousePressed() {
  if (isOverMenu(mouseX, mouseY)) {
    int sliderHit = hitTestSlider(mouseX, mouseY);
    if (sliderHit >= 0) {
      draggingSliderIndex = sliderHit;
      setSliderFromMouse(sliderHit, mouseX);
      return;
    }
    handleMenuClick(mouseX, mouseY);
  }
}

void mouseDragged() {
  if (draggingSliderIndex >= 0) {
    setSliderFromMouse(draggingSliderIndex, mouseX);
  }
}

void mouseReleased() {
  draggingSliderIndex = -1;
}

void keyPressed() {
  if (key == 'e' || key == 'E') {
    emergePreset();
  } else if (key == 's' || key == 'S') {
    captureLiveFrame();
  } else if (key == 'r' || key == 'R') {
    startSequenceCapture();
  }
}
