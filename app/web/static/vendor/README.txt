Third-party files used by the Agent Mind web UI, copied here so the page works with no internet.
They are unmodified copies of the published npm packages, downloaded from
https://cdn.jsdelivr.net/npm/<package>@<version>/<path>, with the package's folder structure kept
(so their own relative imports, such as ../shaders/CopyShader.js, still work).
The import map in ../index.html points to them.

Package    Version  License                   Files (path inside the package)
---------  -------  ------------------------  ------------------------------------------------
three      0.187.0  MIT                       build/three.module.js
                                              build/three.core.js
                                              examples/jsm/controls/OrbitControls.js
                                              examples/jsm/renderers/CSS2DRenderer.js
                                              examples/jsm/postprocessing/EffectComposer.js
                                              examples/jsm/postprocessing/RenderPass.js
                                              examples/jsm/postprocessing/UnrealBloomPass.js
                                              examples/jsm/postprocessing/OutputPass.js
                                              examples/jsm/postprocessing/Pass.js
                                              examples/jsm/postprocessing/ShaderPass.js
                                              examples/jsm/postprocessing/MaskPass.js
                                              examples/jsm/shaders/CopyShader.js
                                              examples/jsm/shaders/LuminosityHighPassShader.js
                                              examples/jsm/shaders/OutputShader.js
marked     18.4.0   MIT                       lib/marked.esm.js
dompurify  3.5.1    Apache-2.0 OR MPL-2.0     dist/purify.es.mjs

Local folders: three/ -> three, marked/ -> marked, dompurify/ -> dompurify.
Copyright: three.js authors; MarkedJS and Christopher Jeffrey; Cure53 and other contributors.
To update a library, download the same paths for the new version and change the version here
and in the comment above the import map in index.html.
