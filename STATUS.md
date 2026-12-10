# visemir — STATUS

## Feito
- Detecção da boca (Moondream, ou caixa à mão com `--mouth/--face`), grid 3x2, máscaras por diferença, tracking, exportação Phaser/Godot (atlas + `visemir.track`).
- Geração das bocas migrada do fal (FLUX 3) para o **Atlas Cloud** com **GPT Image 2.6 Flare edit** (`openai/gpt-image-2.6-flare/edit`), chave `ATLASCLOUD_API_KEY`. O CLI manda uma máscara que libera só a elipse da boca em cada quadro do grid (a mesma elipse que limita a extração das máscaras).
- Tracker passou de homografia para afim (KLT, ECC e SIFT): em rosto pequeno e liso a perspectiva derivava em cisalhamento e perdia o rosto nas piscadas. No `keyed.webm`: de 23 frames perdidos para 0 (confiança mín. 0,82); no `demo` com movimento conhecido, erro de 0,03 px na boca. Formato do `.track.json`/`visemir.track` igual (matrizes 3x3).
- Boca colada sem queixo duplo: a máscara de cada boca fica dentro da pele do rosto (`face_region`), então contorno do queixo e cabelo vêm sempre do frame; o tracker localiza com o recorte inteiro (KLT/SIFT) e faz o ajuste fino (ECC) só no anel em volta da colagem. No `keyed.webm`: resíduo de alinhamento na região do queixo de 1,07 px médio / 3,6 px pior para 0,61 / 2,0; `demo` com movimento conhecido: 0,14 px médio.
- 2026-12-09: primeiro teste num vídeo com alfa (`chromalift/.../keyed.webm`), saídas em `out/keyed_gptimg/`.
- 2026-12-09: **editor de pós-produção** (`python cli.py edit <set> --video <video>`, abre no navegador). Escolher a boca, ver no vídeo, arrastar ou digitar X/Y, keyframes da correção do tracking (em "Todas", interpolados), deslocamento fixo por boca, pincel de máscara (pintar, apagar, −1/+1 px, suavizar, máscara automática), versões de cada boca e "Gerar outra versão" (uma boca só, com ajuste opcional no pedido), desfazer, exportação Phaser 4/Godot/JSON/vídeo já com as correções. Estado em `<set>/edit.json`, versões e máscaras em `<set>/edit/`, exportações em `<set>/exports/<data>/`.
- Prompt das bocas: boca do tamanho da original, mesmo traço e cores chapadas (sem brilho, sem dentes detalhados); U e FV redescritos. Saída em `out/hand/set2/`.
- Vídeo da mão (`out/hand/input.mp4`): a mão perto da boca não quebra o tracking, mas sobra erro de ~6 px nos frames em que ela chega mais perto (14–18, 57–58, 99–101). Fica para corrigir com keyframes no editor.
- Área que o modelo pode redesenhar passou a ser do tamanho da boca (2,2×), com o teto antigo: numa boca pequena a elipse fixa engolia nariz e queixo, e a versão gerada redesenhava o rosto.

## Em andamento
- (nada)

## Próximo
- Corrigir no editor os frames da mão em `out/hand/set2` (14–18, 57–58, 99–101) e exportar.
- Saída com alfa direto no `track` quando a entrada tiver alfa (hoje o vídeo é achatado num fundo cinza e o alfa é reaplicado à mão com ffmpeg).
- Node `Edit Grid` do ComfyUI ainda chama o modelo sem máscara (não recebe a detecção).

## Bloqueado
- Sem `MOONDREAM_API_KEY` nesta máquina: detecção automática indisponível; usar `--mouth/--face`.

## Notas
- A cor da linha do tempo do editor mostra o quanto o entorno da boca difere da referência (correlação do ECC), não o erro de encaixe: cai sempre que a mão chega perto. Serve para saber onde olhar.
- "Gerar outra versão" leva de 40 s a 2 min no Atlas Cloud (≈ US$ 0,09).

## Decisões pendentes
- Manter só o GPT Image 2.6 Flare ou oferecer FLUX 3.1 / Seedream 5.5 como alternativas.
