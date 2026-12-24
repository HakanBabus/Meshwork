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
https://github.com/HakanBabus/Meshwork adresindeki "For agents" bölümünü izleyerek Meshwork'ü kur,
sonra 15 bin üçgenin altında, oyuna hazır bir bilim kurgu ikmal sandığı yap.
```

Eline dokulu bir `model.glb`, tarayıcıda açılan bir görüntüleyici ve ışın izlemeli `hero.png` geçer. Üçgen bütçesi verirsen iki LOD da çıkar.

## Ajanlar için

1. **Kur.** `git` ve [uv](https://docs.astral.sh/uv/getting-started/installation/) gerekir. Python'u uv getirir.

   ```bash
   git clone https://github.com/HakanBabus/Meshwork.git
   cd Meshwork
   uv sync
   ```

2. **Oku:** [`skills/meshwork/SKILL.md`](skills/meshwork/SKILL.md), yaklaşık 1.700 token. Gereken tek dosya bu. `src/` klasörünü okuma.
3. **Yap.** Komutu çalıştır, yazdığı tek `NEXT:` adımını uygula, `SHIPPED` diyene kadar tekrarla.

   ```bash
   uv run -q meshwork forge output/my_model
   ```

4. **Göster:** Kullanıcıya `hero.png` görselini ve `model.glb` bağlantısını ver. Kayıtları kendine sakla.

API için `uv run -q meshwork docs <konu>`. Görseller OpenGL 4.3 ister, önizlemeye 3.3 yeter. Ekran kartı yoksa Mesa ile de çalışır, yalnızca yavaşlar.

<details>
<summary><b>MCP ile kullan</b></summary>

<br/>

Yedi araç var, depoyu indirmek gerekmez. `forge` ile başla.

```json
{
  "mcpServers": {
    "meshwork": {
      "command": "uvx",
      "args": ["--from", "meshwork[mcp] @ git+https://github.com/HakanBabus/Meshwork", "meshwork-mcp"]
    }
  }
}
```

Bütün araçlar ve depodan çalıştırma: [docs/MCP_SETUP.md](docs/MCP_SETUP.md)

</details>

## İş sağlam olana kadar hayır der

```console
$ uv run -q meshwork forge examples/chronograph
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
- **Dosyalar:** GLB, glTF, USDZ, OBJ, STL, PLY, 3MF ve STEP (düz yüzeyli)

Temel kurulum 68 MB. Atari kabini betikten dokulu GLB'ye yaklaşık 3 saniyede çıkar. <sub>(Windows dizüstü, Python 3.12)</sub>

## Hangi iş için hangisi

| | Blender | [Sculta](https://github.com/wrong-nebula/sculta) | **Meshwork** |
| :-- | :-- | :-- | :-- |
| **Ne için seç** | heykel, karakter, animasyon | CAD tarzı parça, minik kurulum | **ajanların yaptığı bitmiş model ve sahneler** |
| **Ajan ne yazar** | `bpy` | kendine özgü bir dil | **düz Python** |
| **Yarım işi durdurur mu** | hayır | geometri kontrolü ve lint | **altı kapı, iki görsel inceleme** |
| **Doku** | düğümler, boyama, baking | düz malzeme değerleri | **prosedürel, ayrıca çizim** |
| **Final görsel** | Cycles, EEVEE | CPU önizlemesi | **GPU ışın izleyici** |
| **Oyun için LOD** | elle | elle | **otomatik** |
| **Lisans** | GPL | GPL-3.0 | **MIT** |

Meshwork'te iskelet, animasyon ve pürüzsüz CAD yüzeyi yok. <sub>Sculta bilgileri kendi README'sinden; üçünü birbiriyle ölçmedik. [Uzun karşılaştırma](docs/VS_SCULTA.md)</sub>

---

<div align="center">

[Beceri](skills/meshwork/SKILL.md) · [MCP](docs/MCP_SETUP.md) · [Mimari](ARCHITECTURE.md) · [MIT](LICENSE)

Güzel bir şey mi yaptın? Forge klasörüyle bir pull request aç.

</div>
