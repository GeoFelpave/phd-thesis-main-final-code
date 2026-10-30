// ============================================================================
// chirps_bysubzone_gee.js  (Google Earth Engine Code Editor)
// Monthly CHIRPS precipitation, 1990-2020, averaged over each IDEAM
// hydrographic subzone (SZH) and elevation band, exported to Google Drive as
// a CSV with columns szh, ym, band, chirps_mm. This is the input to
// compute_chirps_factors_persubzone.py (cauca_chirps_by_subzone_band_monthly.csv).
// Author: Luis FP Velasquez
//
// Before running, set:
//   SZH_ASSET  the uploaded IDEAM subzone polygons (FeatureCollection)
//   SZH_PROP   the polygon attribute holding the subzone code (e.g. 2601);
//              print(subzones.first()) shows the available property names.
// ============================================================================

var SZH_ASSET = 'users/YOUR_USERNAME/ideam_szh_cauca';   // <-- your subzone polygons
var SZH_PROP  = 'COD_SZH';                               // <-- the code attribute (verify!)

var START = '1990-01-01';
var END   = '2021-01-01';           // exclusive
var SCALE = 5566;                   // CHIRPS native (m)
var CUTS  = [1000, 2000, 3500];     // elevation band cut points (match config.ini)

var subzones = ee.FeatureCollection(SZH_ASSET);
print('subzones (check SZH_PROP against these properties):', subzones.first());

// elevation band image: codes 0,1,2,3
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic();
var bandImg = ee.Image(0)
  .where(dem.gt(CUTS[0]), 1)
  .where(dem.gt(CUTS[1]), 2)
  .where(dem.gt(CUTS[2]), 3)
  .rename('eband').toInt();

var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation');

var start = ee.Date(START);
var nMonths = ee.Date(END).difference(start, 'month').round();
var monthList = ee.List.sequence(0, nMonths.subtract(1));

function perMonth(i) {
  var m0 = start.advance(ee.Number(i), 'month');
  var m1 = m0.advance(1, 'month');
  var ym = m0.format('YYYY-MM');
  var cSum = chirps.filterDate(m0, m1).sum().rename('p');     // monthly total, mm
  var comb = cSum.addBands(bandImg);
  // per subzone, mean grouped by elevation band
  var red = comb.reduceRegions({
    collection: subzones,
    reducer: ee.Reducer.mean().group({groupField: 1, groupName: 'band'}),
    scale: SCALE
  });
  return red.map(function (ft) {
    var szh = ft.get(SZH_PROP);
    var groups = ee.List(ft.get('groups'));
    return ee.FeatureCollection(groups.map(function (g) {
      g = ee.Dictionary(g);
      return ee.Feature(null, {szh: szh, ym: ym,
                               band: g.get('band'), chirps_mm: g.get('mean')});
    }));
  }).flatten();
}

var features = ee.FeatureCollection(monthList.map(perMonth)).flatten();

Export.table.toDrive({
  collection: features,
  description: 'cauca_chirps_by_subzone_band_monthly',
  fileNamePrefix: 'cauca_chirps_by_subzone_band_monthly',
  fileFormat: 'CSV',
  selectors: ['szh', 'ym', 'band', 'chirps_mm']
});

Map.centerObject(subzones, 7);
Map.addLayer(bandImg.clip(subzones), {min: 0, max: 3,
  palette: ['#2c7bb6', '#abd9e9', '#fdae61', '#d7191c']}, 'bands');
