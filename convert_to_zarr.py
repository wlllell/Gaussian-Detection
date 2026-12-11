import os
import math
import itertools
import xml.etree.ElementTree as ET
import numpy as np
import openslide
import zarr
from shapely.geometry import Polygon
from shapely.ops import triangulate
from shapely.validation import make_valid
import shapely.affinity
from tqdm import tqdm

def parse_asap_xml(filepath):

    assert os.path.exists(filepath), f"no XML: {filepath}"
    
    tree = ET.parse(filepath) 
    root = tree.getroot()
    annotations = root.find('Annotations')
    assert annotations is not None, f"XML leck 'Annotations' root: {filepath}"

    lym_pts, mon_pts, roi_polys = [], [], []

    for ann in annotations.findall('Annotation'):
        ann_type = ann.get('Type', '').lower()
        group = ann.get('PartOfGroup', '').lower()
        coords_elem = ann.find('Coordinates')
        
        assert coords_elem is not None, f"leck Coordinates data: {filepath}"

        if ann_type == 'dot':
            coord = coords_elem.find('Coordinate')
            assert coord is not None, f"leck Coordinate root: {filepath}"
                
            x, y = float(coord.get('X')), float(coord.get('Y'))
            if group == 'lymphocytes': 
                lym_pts.append([x, y])
            elif group == 'monocytes': 
                mon_pts.append([x, y])
            else:
                assert False, f"unknow '{group}': {filepath}"

        elif ann_type == 'polygon':
            assert group == 'roi', f"~ ROI  '{group}': {filepath}"
            coords = sorted(coords_elem.findall('Coordinate'), key=lambda c: int(c.get('Order', 0)))
            poly_coords = [[float(c.get('X')), float(c.get('Y'))] for c in coords]
            
            assert len(poly_coords) >= 3, f": {filepath}"
            roi_polys.append(poly_coords)
        else:
            assert False, f" '{ann_type}': {filepath}"

    lym_arr = np.array(lym_pts, dtype=np.float32) if len(lym_pts) > 0 else np.empty((0, 2), dtype=np.float32)
    mon_arr = np.array(mon_pts, dtype=np.float32) if len(mon_pts) > 0 else np.empty((0, 2), dtype=np.float32)
    return lym_arr, mon_arr, roi_polys

def save_array_v3(group, name, data, dtype):

    arr = group.create_array(name, shape=data.shape, dtype=dtype)
    arr[...] = data

def convert_dataset_to_zarr(data_dir, output_dir, chunk_size=256):

    assert os.path.exists(data_dir), f"no dataset: {data_dir}"
    os.makedirs(output_dir, exist_ok=True)
    
    img_dir = os.path.join(data_dir, 'images', 'pas-cpg')
    ann_dir = os.path.join(data_dir, 'annotations', 'xml')
    assert os.path.exists(img_dir) and os.path.exists(ann_dir), "leck of images or annotations "
    
    cases = [f.split('.')[0] for f in os.listdir(ann_dir) if f.endswith('.xml')]
    assert len(cases) > 0, "no XML"
    
    for case in tqdm(cases, desc="Converting WSIs to Zarr"):
        img_path = os.path.join(img_dir, f"{case}_PAS_CPG.tif")
        xml_path = os.path.join(ann_dir, f"{case}.xml")
        zarr_path = os.path.join(output_dir, f"{case}.zarr")
        
        assert os.path.exists(img_path), f"leck TIF: {img_path}"
        assert not os.path.exists(zarr_path), f"Zarr exist'，stop {zarr_path}"
        

        lym_pts, mon_pts, roi_polys_coords = parse_asap_xml(xml_path)
        assert len(roi_polys_coords) > 0, f"not find ROI: {xml_path}"
            
        img_slide = openslide.OpenSlide(img_path)
        assert openslide.PROPERTY_NAME_MPP_X in img_slide.properties, f"leck mpp: {case}"
            
        mpp = (float(img_slide.properties[openslide.PROPERTY_NAME_MPP_X]) + 
               float(img_slide.properties[openslide.PROPERTY_NAME_MPP_Y])) / 2.0
        w_wsi, h_wsi = img_slide.dimensions


        shapely_polys = [make_valid(Polygon(coords)) for coords in roi_polys_coords]
        flat_polys = []
        for geom in shapely_polys:
            if geom.geom_type == 'Polygon':
                flat_polys.append(geom)
            elif geom.geom_type == 'MultiPolygon':
                flat_polys.extend(list(geom.geoms))
                
        assert len(flat_polys) > 0, f"no poly: {case}"


        for p1, p2 in itertools.combinations(flat_polys, 2):
            assert not p1.intersects(p2), f"Check ASAP ！Case: {case}"


        root = zarr.open_group(zarr_path, mode='w')
        root.attrs['mpp'] = mpp
        root.attrs['num_rois'] = len(flat_polys)
        

        save_array_v3(root, 'global_lym_pts', lym_pts, 'float32')
        save_array_v3(root, 'global_mon_pts', mon_pts, 'float32')


        for roi_idx, poly in enumerate(flat_polys):
            roi_grp = root.create_group(f"roi_{roi_idx}")
            
            minx, miny, maxx, maxy = poly.bounds
            
 
            pad_minx = int(minx) - chunk_size
            pad_miny = int(miny) - chunk_size
            pad_maxx = int(maxx) + chunk_size
            pad_maxy = int(maxy) + chunk_size
            
            aligned_minx = (pad_minx // chunk_size) * chunk_size
            aligned_miny = (pad_miny // chunk_size) * chunk_size
            aligned_maxx = math.ceil(pad_maxx / chunk_size) * chunk_size
            aligned_maxy = math.ceil(pad_maxy / chunk_size) * chunk_size
            

            offset_x = max(0, aligned_minx)
            offset_y = max(0, aligned_miny)
            end_x = min(w_wsi, aligned_maxx)
            end_y = min(h_wsi, aligned_maxy)
            w, h = end_x - offset_x, end_y - offset_y
            
 
            local_poly = shapely.affinity.translate(poly, xoff=-offset_x, yoff=-offset_y)
            
            valid_tris = [tri for tri in triangulate(local_poly) if local_poly.contains(tri.centroid)]
            assert len(valid_tris) > 0, f"ROI {roi_idx} fail！: {case}"
                
  
            tri_coords = np.array([list(tri.exterior.coords)[:3] for tri in valid_tris], dtype=np.float32)
            tri_weights = np.array([tri.area for tri in valid_tris], dtype=np.float32)

   
            roi_grp.attrs['offset_x'] = offset_x
            roi_grp.attrs['offset_y'] = offset_y
            roi_grp.attrs['local_roi_wkt'] = local_poly.wkt 
            roi_grp.attrs['roi_area_mm2'] = poly.area * ((mpp / 1000.0) ** 2) 
            
            save_array_v3(roi_grp, 'tri_coords', tri_coords, 'float32')
            save_array_v3(roi_grp, 'tri_weights', tri_weights, 'float32')
            

            z_img = roi_grp.create_array('image', shape=(h, w, 3), chunks=(chunk_size, chunk_size, 3), dtype='uint8')
            block_size = 2048 
            
            for y in range(0, h, block_size):
                for x in range(0, w, block_size):
                    cur_w = min(block_size, w - x)
                    cur_h = min(block_size, h - y)
                    img_block = np.array(img_slide.read_region((offset_x + x, offset_y + y), 0, (cur_w, cur_h)).convert("RGB"))
                    z_img[y:y+cur_h, x:x+cur_w, :] = img_block
            
        img_slide.close()


if __name__ == "__main__":
    convert_dataset_to_zarr(
        data_dir="/pat/MONKEY",
        output_dir="/path/monkey_zarr",
        chunk_size=256
    )