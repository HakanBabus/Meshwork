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

## İş sağlam olana kadar hayır der

```console
$ meshwork forge examples/chronograph
brief > build 4.0s > spec > MESH FAIL
  - OPEN_EDGES buckle: 6 open boundary edges in float32 precision.
NEXT: fix the geometry in model.py.
```

| Kapı | Ne ister |
| :-- | :-- |
| **Tanım** (`brief`) | konunun tam adı, kaynakları ve gerçek ölçüleri |
| **Kurulum** (`build`) | çalışan bir betik; yanlış çağrıya doğru imzayı gösterir |
| **Ölçü** (`spec`) | tanıma uyan boyut, parçalar ve üçgen bütçesi |
| **Geometri** (`mesh`) | kapalı, temiz yüzeyler; havada duran hiçbir şey yok |
| **İşçilik** (`craft`) | kenar, yuvarlaklık, ayrıntı, malzeme ve doku ölçeğinden 80/100 |
| **Bakış** (`look`) | görüntülerin iki kez incelenmesi ve en ucuz duran parçanın düzeltilmesi |

<table>
<tr>
<td width="50%"><img src="docs/assets/watch_before.jpg" alt="İlk tur: saatin kadranı çeliğin altında kalmış"/></td>
<td width="50%"><img src="docs/assets/watch_after.jpg" alt="Son hâl: deri kayışlı, ayrıntılı mavi kronograf"/></td>
</tr>
<tr>
<td>Bütün sayılar geçmişti ama kadran gömülüydü. Zorunlu bakış yakaladı. <sub>(Hata bu görsel için yeniden oluşturuldu.)</sub></td>
<td>Teslim edilen hâli. <a href="examples/chronograph/model.py">Betik</a></td>
</tr>
</table>

## Galeri

<img src="docs/assets/gramophone.jpg" alt="Yaprak biçimli pirinç borulu, meşe kasalı ve taş plaklı antika gramofon" width="100%"/>

[Gramofon](examples/gramophone/model.py) · 97 bin üçgen, 24 çizim çağrısı. Kolu, tablası ve ses kolu ayrı kalır, oyunda hareket ettirebilirsin.

<table>
<tr>
<td width="50%"><img src="docs/assets/shrine.jpg" alt="Gün batımında yüzen bir adada kırmızı torii kapısı ve kiraz ağacının altında küçük bir tapınak"/><br/><a href="examples/blossom_shrine/model.py">Kiraz çiçekli tapınak</a> · 128 bin üçgen</td>
<td width="50%"><img src="docs/assets/arcade.jpg" alt="Işıklı tabelası ve ekranında uzaylılar olan atari kabini"/><br/><a href="examples/arcade_cabinet/model.py">Atari kabini</a> · 19 bin</td>
</tr>
<tr>
<td><img src="docs/assets/stadium.jpg" alt="Gece futbol stadyumu"/><br/><a href="examples/football_stadium.py">Stadyum</a> · 12.904 koltuk, 7,1 milyon</td>
<td><img src="docs/assets/alpine.jpg" alt="Ormanlı ve gözetleme kuleli Alp vadisi"/><br/><a href="examples/alpine_map.py">Alp vadisi</a> · aşınmış arazi, 1,6 milyon</td>
</tr>
<tr>
<td><img src="docs/assets/laptop.jpg" alt="Klavyesi ışıklı oyuncu dizüstüsü"/><br/><a href="examples/msi_thin_15.py">Oyuncu dizüstüsü</a> · 19 bin</td>
<td><img src="docs/assets/racket.jpg" alt="Karbon tenis raketi"/><br/><a href="examples/tennis_racket.py">Tenis raketi</a> · örgü teller, 23 bin</td>
</tr>
</table>

Bütün görseller yerleşik ışın izleyiciden, rötuşsuz çıktı.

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
