"""Resumable 1 km landscape aggregation from real fine-resolution rasters."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
import netCDF4
import pyproj
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from .contracts import GRID
from .trees import sha256

FUEL_CODES=tuple(range(91,100))+tuple(range(101,110))+tuple(range(121,125))+tuple(range(141,150))+tuple(range(161,166))+tuple(range(181,190))+tuple(range(201,205))


def geometries(path,crs):
    import geopandas as gpd
    from shapely.geometry import mapping
    source=gpd.read_file(path,engine="pyogrio").to_crs(crs)
    return [(mapping(row.geometry),row.drop(labels="geometry").to_dict()) for _,row in source.iterrows()]


def block_mean(values,rows,cols,factor):
    blocks=np.asarray(values,float).reshape(rows,factor,cols,factor)
    count=np.isfinite(blocks).sum(axis=(1,3))
    total=np.nansum(blocks,axis=(1,3))
    return np.divide(total,count,out=np.full((rows,cols),np.nan),where=count>0).astype("float32")


def build(source_root,output,state_boundary,cwa_boundary,*,block=32,factor=32):
    source_root,output=Path(source_root),Path(output)
    if output.exists():
        raise ValueError("landscape output is immutable; use a new version path")
    output.parent.mkdir(parents=True,exist_ok=True)
    cache=output.parent/(output.stem+"-blocks")
    cache.mkdir(exist_ok=True)
    source_manifest=json.loads((source_root/"source_manifest.json").read_text())
    for name,units in {"dem":"m","fbfm40":"code","canopy_cover":"percent","canopy_height":"m"}.items():
        if source_manifest["products"][name].get("units")!=units:
            raise ValueError(f"verify native source units for {name}")
    state_shapes=geometries(state_boundary,GRID.crs)
    mask=rasterize([(geom,1) for geom,_ in state_shapes],out_shape=(GRID.height,GRID.width),transform=GRID.transform,fill=0).astype("uint8")
    cwa_shapes=geometries(cwa_boundary,GRID.crs)
    offices=("DVN","EAX","LSX","PAH","SGF")
    office_id=rasterize([(geom,offices.index(props.get("CWA",props.get("WFO")))+1) for geom,props in cwa_shapes
                         if props.get("CWA",props.get("WFO")) in offices],out_shape=mask.shape,transform=GRID.transform,fill=0)
    fields=("elevation_m","slope_deg","aspect_sin","aspect_cos","canopy_cover_pct","canopy_height_m",
            "fuel_model_code","burnable_fraction","static_coverage_fraction")
    # LF2024 CH is meters * 10, even though the legacy capture manifest says m.
    # https://landfire.gov/sites/default/files/DataDictionary/2024/LF24_CHADD.pdf
    height_scale=.1 if source_manifest["release"]=="LF2024" else None
    if height_scale is None: raise ValueError("verify LANDFIRE canopy height encoding for this release")
    contract={"grid_fingerprint":GRID.fingerprint,"factor":factor,"canopy_height_scale":height_scale,"source_manifest":sha256(source_root/"source_manifest.json"),
              "state_boundary":sha256(state_boundary),"cwa_boundary":sha256(cwa_boundary)}
    cache_contract=cache/"contract.json"
    if cache_contract.exists() and json.loads(cache_contract.read_text())!=contract:
        raise ValueError("landscape block cache contract mismatch")
    cache_contract.write_text(json.dumps(contract,indent=2)+"\n")
    temporary=output.with_suffix(".nc.tmp")
    with netCDF4.Dataset(temporary,"w") as nc,ExitStack() as stack:
        nc.createDimension("y",GRID.height);nc.createDimension("x",GRID.width);nc.createDimension("fuel_class",len(FUEL_CODES))
        nc.createVariable("x","f8",("x",))[:]=GRID.x
        nc.createVariable("y","f8",("y",))[:]=GRID.y
        nc.createVariable("fuel_class","i2",("fuel_class",))[:]=FUEL_CODES
        nc.createVariable("missouri_mask","u1",("y","x"))[:]=mask
        office=nc.createVariable("office",str,("y","x"))
        office[:]=np.asarray(["",*offices],dtype=object)[office_id]
        for name in fields:
            nc.createVariable(name,"f4",("y","x"),zlib=True,complevel=4,fill_value=np.nan)
        nc.createVariable("fuel_fraction","f4",("fuel_class","y","x"),zlib=True,complevel=4,fill_value=np.nan)
        nc.grid_fingerprint=GRID.fingerprint;nc.crs=GRID.crs;nc.source_release=source_manifest["release"]
        nc.subcell_resolution_m=GRID.resolution_m/factor
        nc.terrain_method="derive slope/aspect on projected fine grid before area aggregation"
        fine_transform=GRID.transform*rasterio.Affine.scale(1/factor)
        readers={}
        for name in ("dem","fbfm40","canopy_cover","canopy_height"):
            source=stack.enter_context(rasterio.open(source_root/f"{name}.tif"))
            readers[name]=stack.enter_context(WarpedVRT(source,crs=GRID.crs,transform=fine_transform,
                width=GRID.width*factor,height=GRID.height*factor,nodata=np.nan,dtype="float32",
                resampling=Resampling.nearest if name=="fbfm40" else Resampling.bilinear))
        for row in range(0,GRID.height,block):
            for col in range(0,GRID.width,block):
                nr,nc_=min(block,GRID.height-row),min(block,GRID.width-col)
                path=cache/f"r{row}_c{col}.npz"
                if path.exists():
                    with np.load(path,allow_pickle=False) as data: values={name:data[name] for name in data.files}
                else:
                    window=Window(col*factor,row*factor,nc_*factor,nr*factor)
                    fuel=readers["fbfm40"].read(1,window=window)
                    coverage=np.isin(fuel,FUEL_CODES)
                    fractions=np.stack([block_mean((fuel==code).astype(float),nr,nc_,factor) for code in FUEL_CODES])
                    dominant=np.asarray(FUEL_CODES)[fractions.argmax(axis=0)].astype("float32")
                    coverage_fraction=block_mean(coverage.astype(float),nr,nc_,factor)
                    dominant[coverage_fraction==0]=np.nan
                    # One fine-pixel halo prevents slope seams at block boundaries.
                    left,top=max(0,col*factor-1),max(0,row*factor-1)
                    right,bottom=min(GRID.width*factor,(col+nc_)*factor+1),min(GRID.height*factor,(row+nr)*factor+1)
                    dem=readers["dem"].read(1,window=Window(left,top,right-left,bottom-top))
                    gy,gx=np.gradient(dem,GRID.resolution_m/factor)
                    selection=(slice(row*factor-top,(row+nr)*factor-top),slice(col*factor-left,(col+nc_)*factor-left))
                    elevation=dem[selection];slope=np.degrees(np.arctan(np.hypot(gx,gy)))[selection]
                    angle=np.arctan2(-gx,gy)[selection]
                    values={"elevation_m":block_mean(elevation,nr,nc_,factor),"slope_deg":block_mean(slope,nr,nc_,factor),
                        "aspect_sin":block_mean(np.sin(angle),nr,nc_,factor),"aspect_cos":block_mean(np.cos(angle),nr,nc_,factor),
                        "canopy_cover_pct":block_mean(readers["canopy_cover"].read(1,window=window),nr,nc_,factor),
                        "canopy_height_m":block_mean(readers["canopy_height"].read(1,window=window)*height_scale,nr,nc_,factor),
                        "fuel_model_code":dominant,"static_coverage_fraction":coverage_fraction,
                        "burnable_fraction":fractions[[code>=101 for code in FUEL_CODES]].sum(axis=0),"fuel_fraction":fractions}
                    temp=path.with_suffix(".tmp.npz");np.savez_compressed(temp,**values);temp.replace(path)
                for name in fields: nc[name][row:row+nr,col:col+nc_]=values[name]
                nc["fuel_fraction"][:,row:row+nr,col:col+nc_]=values["fuel_fraction"]
            print(json.dumps({"stage":"landscape","rows_complete":min(row+block,GRID.height),"total_rows":GRID.height}),flush=True)
    temporary.replace(output)
    manifest={**contract,"schema":"hybrid-landscape-v1","file":output.name,"sha256":sha256(output),
              "source_release":source_manifest["release"],"subcell_resolution_m":GRID.resolution_m/factor,
              "fuel_codes":list(FUEL_CODES),"source_provenance":source_manifest}
    output.with_suffix(".json").write_text(json.dumps(manifest,indent=2)+"\n")
    return output


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--state-boundary",type=Path,required=True);parser.add_argument("--cwa-boundary",type=Path,required=True)
    args=parser.parse_args()
    print(build(args.source,args.output,args.state_boundary,args.cwa_boundary))
