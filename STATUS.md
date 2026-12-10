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
- Boca colada presa à boca original (2026-12-09): num giro de cabeça o contorno do rosto e o queixo andam menos que a boca, e o tracker, que se guia por eles, deixava a colagem "nadando" até 2,5 px (`keyed.webm`) e 5,8 px (vídeo da mão) atrás dela, indo e voltando com o movimento. Agora cada frame termina ancorado na boca original (achada com subpixel; onde ela abre ou é coberta, interpolado entre os vizinhos; suavização curta no tempo). Nos frames de boca fechada: 2,8 px → 0,12 px médio (mão) e 1,3 px → 0,10 px (`keyed.webm`); `demo` com movimento conhecido segue 0,14 px. Comparações em `out/hand/compare_ancora.mp4` e `out/keyed_gptimg/compare_ancora.mp4`. Tracks em cache do editor são refeitos sozinhos (`TRACKER_VERSION`).
- Boca colada sem esticar (2026-12-09): a afim do tracker esticava a boca até 38% na vertical e inclinava até ~11° (puxada pelo queixo e pelas mãos). Comparando cada tipo de deformação com a boca original dos vídeos, a colagem agora usa só posição, tamanho uniforme e giro (o da direção horizontal do rosto). Semelhança da boca com a original: 0,905 → 0,947 (mão) e 0,970 → 0,984 (`keyed.webm`); posição 0,14 / 0,08 px; `demo` 0,13 px. Comparações em `out/hand/compare_deformacao.mp4`, `out/keyed_gptimg/compare_deformacao.mp4` e `out/hand/deformacao_antes_depois.png`.
- Editor: chave "Girar junto com o rosto" (por vídeo, ligada por padrão). As bocas (versões, máscaras, deslocamentos) são do personagem e valem para qualquer animação dele: `cli.py edit <set> --video <outra animação>` abre as mesmas bocas com keyframes e giro próprios daquele vídeo; exporta em `exports/<vídeo>_<data>/`. `edit.json` antigo migra sozinho.
- Área que o modelo pode redesenhar passou a ser do tamanho da boca (2,2×), com o teto antigo: numa boca pequena a elipse fixa engolia nariz e queixo, e a versão gerada redesenhava o rosto.

## Em andamento
- (nada)

## Próximo
- Reabrir o editor no vídeo da mão e conferir se ainda sobra algo para keyframes (o erro dos frames 14–18, 57–58, 99–101 era esse deslize, já corrigido no tracking).
- Quando a boca original abre no vídeo (frames 0, 40, 80 do vídeo da mão), ela pode aparecer por baixo da colagem: a máscara cobre só a boca fechada da referência.
- Saída com alfa direto no `track` quando a entrada tiver alfa (hoje o vídeo é achatado num fundo cinza e o alfa é reaplicado à mão com ffmpeg).
- Node `Edit Grid` do ComfyUI ainda chama o modelo sem máscara (não recebe a detecção).

## Bloqueado
- Sem `MOONDREAM_API_KEY` nesta máquina: detecção automática indisponível; usar `--mouth/--face`.

## Notas
- Dois editores abertos ao mesmo tempo no mesmo set (duas animações) gravam o mesmo `edit.json`: o último a salvar apaga o que o outro gravou. Abrir uma animação por vez.
- O deslocamento da boca MBP em `out/hand/set2` (−2; 2,25) foi feito com o tracking antigo, que deslizava: conferir se ainda é necessário.
- A cor da linha do tempo do editor mostra o quanto o entorno da boca difere da referência (correlação do ECC), não o erro de encaixe: cai sempre que a mão chega perto. Serve para saber onde olhar.
- "Gerar outra versão" leva de 40 s a 2 min no Atlas Cloud (≈ US$ 0,09).

## Decisões pendentes
- Manter só o GPT Image 2.6 Flare ou oferecer FLUX 3.1 / Seedream 5.5 como alternativas.
