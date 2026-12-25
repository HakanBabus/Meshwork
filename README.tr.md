<div align="center">

[English](README.md) · **Türkçe**

# Meshwork

**Yapay zekâ ajanının gerçekten bitirebildiği 3D modeller.**

[![Testler](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml/badge.svg)](https://github.com/HakanBabus/Meshwork/actions/workflows/tests.yml)
![Python 3.11 - 3.13](https://img.shields.io/badge/python-3.11–3.13-3776AB?logo=python&logoColor=white)
![MCP hazır](https://img.shields.io/badge/MCP-haz%C4%B1r-8A2BE2)
![MIT lisansı](https://img.shields.io/badge/lisans-MIT-2ea44f)

<img src="docs/assets/living_room.jpg" alt="Alacakaranlıkta oturma odası: yanan şömine, krem koltuk, desenli halı ve sıcak lambalar" width="100%"/>

*"Sıcak, modern bir oturma odası yap."* Tek cümle, 12 dakika, Claude Sonnet 5.6. [Betiği gör](examples/living_room/model.py).<br/>
<sub>Sonradan rötuş: üç battaniye 1 cm indirildi, motordaki parke malzemesi iyileştirildi.</sub>

[Film](#film) · [Nasıl çalışır](#nasil-calisir) · [Galeri](#galeri) · [Kurulum](#ajanlar-için) · [Karşılaştırma](#hangi-iş-için-hangisi)

</div>

## Bunu ajanına yapıştır

```text
https://raw.githubusercontent.com/HakanBabus/Meshwork/master/skills/meshwork/SKILL.md dosyasını izle
ve 15 bin üçgenin altında, oyuna hazır bir bilim kurgu ikmal sandığı yap.
```

Eline dokulu bir `model.glb`, tarayıcıda açılan bir görüntüleyici ve ışın izlemeli `hero.png` geçer. Üçgen bütçesi verirsen oyunun için iki LOD ve çarpışma şekilleri de çıkar:

<img src="docs/assets/game_files.jpg" alt="Aynı gramofon üç kez: 97.600 üçgenli tam model, 17.162 üçgenli ikinci LOD ve 18 renkli dışbükey çarpışma şekli" width="100%"/>

<sub>GLB dosyaları resmi Khronos doğrulayıcısından hatasız geçer ve Blender 4.5'e doğru ölçüde aktarılır. Godot, Unity ve Unreal aktarımı henüz denenmedi.</sub>

## Hareket eder

<img src="docs/assets/little_gardener.webp" alt="Küçük sarı bir robot saksıya yanaşır, su döker, kırmızı bir çiçek büyüyüp açılır" width="270" align="right"/>

Yalnızca oyun modelleri değil, her model hareket edebilir: açılan kapak, dönen kol, çok eklemli robot kolu, eğilen dal, kendi kendine birleşen ürün.

```python
s.movable("lid", "lid_*", pivot="hinge")
s.animate("lid", "open", turn=("x", -100), seconds=0.8)
s.assemble()   # tek satırda parçalı görünüm
```

- Hareketler GLB'nin içinde gelir. Blender 4.5 kemikleriyle birlikte açar, tarayıcıdaki görüntüleyicide her biri için bir düğme vardır.
- Her hareket teslimden önce oynatılıp denetlenir. Kasasının içinden geçen kapı ya da yuvasından çıkan çekmece kabul edilmez.
- Betiğe kamera çekimleri de yazılabilir. `meshwork film` bunları yatay ya da 9:16 MP4 yapar; altyazı, hareket bulanıklığı ve kendi müziğinle.

[Bu kısa filmin betiği](examples/little_gardener/model.py) · `meshwork docs animation`

<br clear="right"/>

## Önce kendin dene

`git` ve [uv](https://docs.astral.sh/uv/getting-started/installation/) gerekir. Python'u uv getirir. Bu komut galerideki atari kabinini yapar ve tarayıcıda açar:

```bash
uvx --from git+https://github.com/HakanBabus/Meshwork meshwork demo --open
```

Görsel çıkmazsa aynı şekilde `meshwork doctor` çalıştır. Neyin eksik olduğunu söyler.

<details>
<summary><b>Claude Code eklentisi olarak kur</b></summary>

<br/>

```bash
claude plugin marketplace add HakanBabus/Meshwork
claude plugin install meshwork@meshwork
```

Beceri ve MCP sunucusu birlikte gelir. Sonra modeli istemen yeter.

</details>

<a id="film"></a>

## İki model, bir kısa film

<img src="docs/assets/film/preview.webp" alt="Sessiz döngü: fırtınada bir balıkçı teknesi, lambayı yakan fener bekçisi, tekneyi bulan ışık ve sabah iskeledeki tekne" width="100%"/>

*"Bir Işık Yeter"*, 30 saniyelik bir film. Tekne fırtınada yolunu kaybeder, bekçi feneri yakar, sabah herkes kavuşur. Buradaki, 9 saniyelik sessiz bir kesit.

<table>
<tr>
<td width="50%"><img src="docs/assets/cards/lighthouse.jpg" alt="Kayalık adada kırmızı beyaz deniz feneri, bekçi evi ve ahşap iskele"/><br/><a href="examples/lighthouse/model.py">Deniz feneri</a> · 121 bin üçgen, 5,1 MB GLB</td>
<td width="50%"><img src="docs/assets/cards/fishing_boat.jpg" alt="Kaptan köşkü ışıklı, direkli, lastik usturmaçalı mavi ahşap balıkçı teknesi"/><br/><a href="examples/fishing_boat/model.py">Balıkçı teknesi</a> · 68 bin üçgen, 3,2 MB GLB</td>
</tr>
</table>

**Meshwork'ün yaptığı:** yalnızca fener adası ve tekne. Deniz, gökyüzü, yağmur, ışık huzmesi ve kamera, film için yazılmış ayrı bir WebGL2 çizicisinden geliyor. İnsanlar 2D siluet. Blender kullanılmadı.

<details>
<summary><b>Filmden başka kareler</b></summary>

<br/>

<table>
<tr>
<td width="50%"><img src="docs/assets/film/boat.jpg" alt="Karanlık dalgalarda, kaptan köşkü ışıldayan tekne"/></td>
<td width="50%"><img src="docs/assets/film/light.jpg" alt="Lamba yanarken balkondaki bekçi"/></td>
</tr>
<tr>
<td><img src="docs/assets/film/beam.jpg" alt="Kulenin üstünden bakış: ışık tekneye ulaşıyor"/></td>
<td><img src="docs/assets/film/morning.jpg" alt="Sabah: tekne fenerin altındaki iskelede"/></td>
</tr>
</table>

</details>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/lods.tr.dark.svg"/>
<img src="docs/assets/charts/lods.tr.light.svg" alt="Sürümlere göre üçgen sayısı. Deniz feneri: tam 120.560, LOD 1 66.952, LOD 2 37.976. Balıkçı teknesi: tam 68.132, LOD 1 27.646, LOD 2 9.584." width="100%"/>
</picture>

<a id="nasil-calisir"></a>

## İş sağlam olana kadar hayır der

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/flow.tr.dark.svg"/>
<img src="docs/assets/charts/flow.tr.light.svg" alt="Cümlen altı kapıdan geçer: tanım, kurulum, ölçü, geometri, işçilik, bakış. Geçemeyen kapı tek bir sonraki adımı söyler ve betik yeniden çalışır. Sonunda dosyalar hazırdır." width="100%"/>
</picture>

```console
$ uv run -q meshwork forge examples/chronograph
brief > build 4.0s > spec > MESH FAIL
  - OPEN_EDGES buckle: 6 open boundary edges in float32 precision.
NEXT: fix the geometry in model.py.
```

Sayılar yetmez. Son kapı, ajanı görüntülere iki kez bakmaya ve en ucuz duran parçayı düzeltmeye zorlar.

<table>
<tr>
<td width="50%"><img src="docs/assets/watch_before.jpg" alt="İlk tur: saatin kadranı çeliğin altında kalmış"/></td>
<td width="50%"><img src="docs/assets/watch_after.jpg" alt="Son hâl: deri kayışlı, ayrıntılı mavi kronograf"/></td>
</tr>
<tr>
<td><b>Önce.</b> Bütün sayılar geçmişti ama kadran gömülüydü. <sub>(Hata bu görsel için yeniden oluşturuldu.)</sub></td>
<td><b>Sonra.</b> Zorunlu bakış yakaladı, teslim edilen bu.</td>
</tr>
</table>

## Galeri

<table>
<tr>
<td width="33%"><img src="docs/assets/cards/gramophone.jpg" alt="Yaprak biçimli pirinç borulu antika gramofon"/><br/><a href="examples/gramophone/model.py">Gramofon</a><br/><sub>Kolu ve ses kolu hareket edebilir</sub></td>
<td width="33%"><img src="docs/assets/cards/shrine.jpg" alt="Kiraz ağacının altında kırmızı torii kapısı ve küçük bir tapınak"/><br/><a href="examples/blossom_shrine/model.py">Kiraz çiçekli tapınak</a><br/><sub>Gün batımında yüzen bir ada</sub></td>
<td width="33%"><img src="docs/assets/cards/arcade.jpg" alt="Işıklı tabelası ve ekranında uzaylılar olan atari kabini"/><br/><a href="examples/arcade_cabinet/model.py">Atari kabini</a><br/><sub>Ekranı ve yan resimleri çizim</sub></td>
</tr>
<tr>
<td><img src="docs/assets/cards/stadium.jpg" alt="Gece futbol stadyumu"/><br/><a href="examples/football_stadium.py">Stadyum</a><br/><sub>12.904 koltuk</sub></td>
<td><img src="docs/assets/cards/alpine.jpg" alt="Ormanlı ve gözetleme kuleli Alp vadisi"/><br/><a href="examples/alpine_map.py">Alp vadisi</a><br/><sub>Aşınmış arazi ve orman</sub></td>
<td><img src="docs/assets/cards/chronograph.jpg" alt="Deri kayışlı mavi kronograf"/><br/><a href="examples/chronograph/model.py">Kronograf</a><br/><sub>Çelik, deri, baskılı kadran</sub></td>
</tr>
<tr>
<td><img src="docs/assets/cards/laptop.jpg" alt="Klavyesi ışıklı oyuncu dizüstüsü"/><br/><a href="examples/msi_thin_15.py">Oyuncu dizüstüsü</a><br/><sub>Arkadan aydınlatmalı tuşlar</sub></td>
<td><img src="docs/assets/cards/racket.jpg" alt="Karbon tenis raketi"/><br/><a href="examples/tennis_racket.py">Tenis raketi</a><br/><sub>Örgü teller</sub></td>
<td><img src="docs/assets/cards/pickaxe.jpg" alt="Dövme çelik başlı, ahşap saplı kazma"/><br/><a href="examples/pickaxe.py">Kazma</a><br/><sub>Dövme baş, ahşap sap</sub></td>
</tr>
</table>

Galerideki bütün görseller yerleşik ışın izleyiciden çıktı. Kırpıldı, rötuşlanmadı.

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/triangles.tr.dark.svg"/>
<img src="docs/assets/charts/triangles.tr.light.svg" alt="Örneklerin üçgen sayısı: kazma 13.100; atari kabini 19.272; oyuncu dizüstüsü 19.474; tenis raketi 22.552; balıkçı teknesi 68.132; kronograf 74.398; gramofon 97.480; deniz feneri 120.560; çiçekli tapınak 128.424; oturma odası 281.804. Alp vadisi 1,6 milyon, stadyum 7,1 milyon." width="100%"/>
</picture>

## Ajanlar için

1. **Kur.** İndirilecek depo yok. `git` ve [uv](https://docs.astral.sh/uv/getting-started/installation/) yeter.

2. **Oku:** [`skills/meshwork/SKILL.md`](skills/meshwork/SKILL.md), yaklaşık 1.700 token. Gereken tek dosya bu. `src/` klasörünü okuma.
3. **Yap.** Komutu çalıştır, yazdığı tek `NEXT:` adımını uygula, `SHIPPED` diyene kadar tekrarla.

   ```bash
   uvx -q --from git+https://github.com/HakanBabus/Meshwork meshwork forge output/my_model
   ```

4. **Göster:** Kullanıcıya `hero.png` görselini ve `model.glb` bağlantısını ver. Kayıtları kendine sakla.

API için aynı şekilde `meshwork docs <konu>`. Görseller OpenGL 4.3 ister, önizlemeye 3.3 yeter. Ekran kartı yoksa Mesa ile de çalışır, yalnızca yavaşlar.

<details>
<summary><b>MCP ile kullan</b></summary>

<br/>

Yedi araç var. `forge` ile başla.

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/HakanBabus/Meshwork", "--with", "mcp", "meshwork-mcp"]
    }
  }
}
```

Bütün araçlar, depodan çalıştırma ve sık sorunların çözümü: [docs/MCP_SETUP.md](docs/MCP_SETUP.md)

</details>

## İçinde ne var

- **Şekiller:** pahlı katılar, süpürme, loft, torna, boole işlemleri, SDF, kumaş ve yastık
- **Dünyalar:** aşınmış arazi, nehir, ağaç, kaya, ot ve on binlerce kopya
- **Yüzeyler:** ahşap, metal, deri, taş, dokuma kumaş ve etiketlerle çizimler için tuval
- **Hareket:** eklemler, anahtar kareler, yol takibi, parçayı büken kemikler, parçalı görünüm ve video
- **Dosyalar:** GLB, glTF, USDZ, OBJ, STL, PLY, 3MF ve STEP (düz yüzeyli)

Temel kurulum 68 MB. Atari kabini betikten dokulu GLB'ye yaklaşık 3 saniyede çıkar. <sub>(Windows dizüstü, Python 3.12)</sub>

## Hangi iş için hangisi

| | Blender | [Sculta](https://github.com/wrong-nebula/sculta) | **Meshwork** |
| :-- | :-- | :-- | :-- |
| **Ne için seç** | heykel, organik karakter, her tür animasyon | CAD tarzı parça, minik kurulum | **ajanların yaptığı bitmiş model ve sahneler** |
| **Ajan ne yazar** | `bpy` | kendine özgü bir dil | **düz Python** |
| **Yarım işi durdurur mu** | hayır | geometri kontrolü ve lint | **altı kapı, iki görsel inceleme** |
| **Doku** | düğümler, boyama, baking | düz malzeme değerleri | **prosedürel, ayrıca çizim** |
| **Final görsel** | Cycles, EEVEE | CPU önizlemesi | **GPU ışın izleyici** |
| **Oyun için LOD ve çarpışma** | elle | elle | **otomatik** |
| **Lisans** | GPL | GPL-3.0 | **MIT** |

Meshwork'te yüz mimikleri, kas, kumaş fiziği ve pürüzsüz CAD yüzeyi yok. <sub>Sculta bilgileri kendi README'sinden; üçünü birbiriyle ölçmedik. [Uzun karşılaştırma](docs/VS_SCULTA.md)</sub>

---

<div align="center">

[Beceri](skills/meshwork/SKILL.md) · [MCP](docs/MCP_SETUP.md) · [Mimari](ARCHITECTURE.md) · [MIT](LICENSE)

Güzel bir şey mi yaptın? Forge klasörüyle bir pull request aç.

</div>
