# Prisma — prismas, refracciones y lens flares para DaVinci Resolve

Herramienta **original** para DaVinci Resolve en la misma categoría que los
plugins de efectos ópticos tipo Iris: filtro de prisma real, prisma
multifacetado, vidrio acanalado, vidrio líquido y lens flare generado a partir
de las luces de la imagen. Todo con dispersión cromática espectral (el arcoíris
sale de la imagen misma, no de un overlay).

![Vista previa](docs/preview.png)

Se entrega en tres formatos que comparten el mismo código GPU:

| Archivo | Dónde se usa | Requiere |
|---|---|---|
| `dist/Prisma.fuse` | Página **Fusion** (nodo `Prisma`) | Resolve 17+ (gratis o Studio) |
| `dist/Prisma.setting` | Páginas **Edit / Cut** (efecto arrastrable) | Instalar también el `.fuse` |
| `dist/Prisma.dctl` | Página **Color** (en un nodo, vía ResolveFX DCTL) | Resolve **Studio** |

## Instalación

**Fuse (Fusion):** copia `Prisma.fuse` en la carpeta Fuses y reinicia Resolve.

- macOS: `~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Fuses/`
- Windows: `%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Fuses\`
- Linux: `~/.local/share/DaVinciResolve/Fusion/Fuses/`

En Fusion: `Shift+Espacio` → busca **Prisma** (o menú *Add Tool → Fuses → Prisma*).

**Efecto para Edit/Cut:** además del `.fuse`, copia `Prisma.setting` en
`.../Fusion/Templates/Edit/Effects/` (misma raíz que la carpeta Fuses). Aparece
en *Effects → Toolbox → Effects* y se arrastra al clip.

**DCTL (Color):** copia `Prisma.dctl` en la carpeta LUT de Resolve y reinicia.

- macOS: `/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT/`
- Windows: `C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\LUT\`
- Linux: `/opt/resolve/LUT/`

En la página Color, arrastra el efecto **DCTL** a un nodo y elige *Prisma*.
Consejo: ponlo en su propio nodo **antes** de tu look, para que el efecto se
gradúe junto con la imagen.

## Modos

- **Split Prism**: un borde de prisma cruza el cuadro (Center + Angle); del otro
  lado aparece una copia desplazada con franjas espectrales. *Mirror Ghost*
  convierte la copia en un reflejo (acromático, como en la física real).
- **Facet Prism**: prisma de N caras alrededor de un centro limpio; cada cara
  empuja una copia hacia afuera. El clásico look de "fractal filter".
- **Fluted Glass**: vidrio acanalado; cada canal es una pequeña lente cilíndrica.
- **Liquid Glass**: refracción orgánica y suave, como mirar a través de vidrio
  antiguo o agua.

## Controles

| Control | Qué hace |
|---|---|
| Center / Angle | Posición y orientación del prisma (borde, caras o canales) |
| Ghost Offset | Cuánto se desplaza la copia (fracción del alto del cuadro) |
| Ghost Opacity | Opacidad de la copia (Split / Facet) |
| Edge Softness | Suavidad del borde del prisma |
| Facets / Clear Center | Número de caras y radio de la zona central limpia |
| Rib Width | Ancho de cada canal (Fluted) |
| Glass Scale / Refraction | Frecuencia y fuerza de la refracción (Fluted / Liquid) |
| Dispersion | Separación espectral: cuánto se abre el arcoíris |
| Spectral Samples | Calidad de la dispersión (más = más suave, más lento) |
| Edge Rainbow / Rainbow Width | Franja de arcoíris en los bordes del prisma |
| Flare Amount / Threshold | Intensidad del flare y desde qué brillo se activa (admite HDR > 1.0) |
| Flare Ghosts / Ghost Spacing | Cadena de reflejos internos reflejados por el centro óptico |
| Halo / Halo Radius | Anillo cromático alrededor del centro |
| Mix | Mezcla global con el original |

Todas las distancias son relativas al alto del cuadro, así que el resultado es
igual en proxy, HD o 4K.

## Desarrollo

El código GPU vive en `src/prisma_core.h` y los controles en `tools/build.py`.
No edites `dist/` a mano:

```bash
python3 tools/build.py        # genera dist/Prisma.fuse, .dctl y .setting
python3 tests/run_tests.py    # compila el kernel en CPU, verifica y genera build/contact_sheet.png
```

Las pruebas emulan los builtins de Fusion (DVIP) y DCTL en C++ y verifican:
passthrough exacto sin efecto, Mix = 0, que sin dispersión no aparezca color,
salida finita en todos los modos y que Fuse y DCTL den el mismo resultado.

**Pendiente:** el código está probado en la emulación de CPU, pero aún no en
Resolve. Si Resolve muestra un error al cargar el Fuse, revisa la consola de
Fusion (*Workspace → Console*) y abre un issue con el mensaje.
