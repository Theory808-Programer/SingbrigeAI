# SignBridge - Hand Studio

Editor de manos + generador de SVG + benchmark para el visor de SignBridge.

## Integración en SignBridge

En la pestaña **Guía de Señas**, selecciona una seña y pulsa **Crear / editar SVG**.
El editor abre la pose correspondiente; si aún no existe, crea una pose inicial. Al
guardar una pose desde el editor abierto por SignBridge, también se regenera su SVG en
`assets/svgs/` y se actualiza únicamente el campo `svg` de esa seña en `signs_guide.json`.
Después, pulsa **Actualizar** en la guía para recargar la vista previa; no es necesario
cerrar el editor. **Exportar todas** también vincula las poses que tengan una entrada
correspondiente en la guía.

Las 27 ilustraciones del abecedario están en `assets/svgs/`; el visor utiliza el motor
SVG optimizado. Esta integración no modifica el backend de reconocimiento.

## Editor
    cd hand_studio_signbridge\hand_studio
    python hand_editor.py            # abre poses.json (las 27 letras)
* Arrastra la punta (circulo blanco) de un dedo: se dobla y abre solo.
* Sliders: flexion y giro por falange, apertura, capa, rotacion, mover, espejo.
* Orientación de la mano Frontal/Lateral: el modo lateral coloca la mano de perfil en la
  edición y también se guarda/exporta en el SVG. Selecciona una punta y arrástrala o ajusta
  la flexión con los controles.
  Activa "Usar segunda mano" para editar y guardar señas de dos manos; selecciona Principal
  o Segunda para cambiar cuál editas. La segunda comienza espejada.
* Vista real (200x150, como la dibuja la app) y vista lateral de referencia.
  Ctrl+Z deshace, Ctrl+S guarda.
* Exportar SVG (uno) / Exportar todas / Copiar SVG. Sin editor: `python hand_rig.py poses.json salida/`.

## Benchmark
    python benchmark_engine.py           # sin ventana
    python benchmark_engine.py --tk      # ademas con tk.Canvas real (necesita pantalla)
    python benchmark_engine.py --write   # escribe estres/mosaico_864.svg
SVG de estres listos: `estres/mosaico_54.svg` y `mosaico_216.svg` (copialos a assets/svgs y
apunta una sena de prueba a ellos para verlos en la app).

## Pruebas
    python test_hand_studio.py
