// Binding to pinned upstream NFDRS4 DeadFuelMoisture, whose source headers
// retain their GPL-2.0-or-later notices. No alternative moisture equation.
#include <cstdio>
#include <ctime>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "deadfuelmoisture.h"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

class FuelGrid {
    size_t count;
    std::vector<std::unique_ptr<DeadFuelMoisture>> sticks;
public:
    explicit FuelGrid(Array initial) {
        if(initial.ndim()!=2 || initial.shape(0)!=4 || initial.shape(1)<=0) throw std::invalid_argument("initial state must be (4,cells)");
        count=initial.shape(1);
        sticks.reserve(4*count);
        auto values=initial.unchecked<2>();
        for(int fuel=0;fuel<4;fuel++) for(size_t i=0;i<count;i++) {
            double moisture=values(fuel,i);
            if(!std::isfinite(moisture) || moisture<0 || moisture>150) throw std::invalid_argument("invalid initial moisture percent");
            DeadFuelMoisture* p = fuel==0 ? DeadFuelMoisture::createDeadFuelMoisture1("smf") :
                fuel==1 ? DeadFuelMoisture::createDeadFuelMoisture10("smf") :
                fuel==2 ? DeadFuelMoisture::createDeadFuelMoisture100("smf") : DeadFuelMoisture::createDeadFuelMoisture1000("smf");
            p->setRandomSeed(0);
            p->setPertubateColumn(false);
            p->initializeEnvironment(20.,.5,0.,0.,20.,.5,moisture/100.);
            sticks.emplace_back(p);
        }
    }

    py::array_t<float> update(Array temperature,Array humidity,Array radiation,Array rain,double elapsed=1.) {
        for(auto* a:{&temperature,&humidity,&radiation,&rain})
            if(a->ndim()!=1 || size_t(a->size())!=count) throw std::invalid_argument("weather vectors must match active cells");
        if(!(elapsed>0 && elapsed<=24)) throw std::invalid_argument("elapsed hours must be in (0,24]");
        py::array_t<float> result({size_t(4),count});
        auto out=result.mutable_unchecked<2>();
        auto t=temperature.unchecked<1>(),h=humidity.unchecked<1>(),s=radiation.unchecked<1>(),r=rain.unchecked<1>();
        {
            py::gil_scoped_release release;
            for(size_t i=0;i<count;i++) for(int fuel=0;fuel<4;fuel++) {
                if(!std::isfinite(t(i)) || !std::isfinite(h(i)) || !std::isfinite(s(i)) || !std::isfinite(r(i)) ||
                   h(i)<0 || h(i)>100 || r(i)<0 || s(i)<0) {out(fuel,i)=NAN;continue;}
                // Upstream input is RH fraction, rainfall cm, and W/m2.
                bool ok=sticks[fuel*count+i]->update(elapsed,t(i),h(i)/100.,s(i),r(i)/10.,.0218,true);
                out(fuel,i)=ok ? float(100.*sticks[fuel*count+i]->meanWtdMoisture()) : NAN;
            }
        }
        return result;
    }

    py::array_t<float> moisture() const {
        py::array_t<float> result({size_t(4),count});
        auto out=result.mutable_unchecked<2>();
        for(int fuel=0;fuel<4;fuel++) for(size_t i=0;i<count;i++) out(fuel,i)=float(100.*sticks[fuel*count+i]->meanWtdMoisture());
        return result;
    }

    void anchor10(Array desired,Array gain) {
        if(size_t(desired.size())!=count || size_t(gain.size())!=count) throw std::invalid_argument("anchor vectors must match active cells");
        auto target=desired.unchecked<1>(),weight=gain.unchecked<1>();
        for(size_t i=0;i<count;i++) if(std::isfinite(target(i)) && target(i)>=0 && target(i)<=150 && weight(i)>0) {
            auto& stick=sticks[count+i];
            auto state=stick->GetState();
            double correction=std::min(weight(i),1.)*(target(i)/100.-stick->meanWtdMoisture());
            for(auto& value:state.m_w) value=float(std::max(0.,std::min(1.5,double(value)+correction)));
            if(!stick->SetState(state)) throw std::runtime_error("NFDRS anchor state rejected");
        }
    }

    void save(const std::string& path) {
        FILE* file=std::fopen(path.c_str(),"wb");
        if(!file) throw std::runtime_error("cannot create NFDRS checkpoint");
        const char magic[8]={'S','M','F','D','F','M','0','1'};
        uint64_t size=count;
        bool ok=std::fwrite(magic,1,8,file)==8 && std::fwrite(&size,sizeof(size),1,file)==1;
        for(auto& stick:sticks) if(ok) {auto state=stick->GetState();ok=state.SaveState(file);}
        std::fclose(file);
        if(!ok) throw std::runtime_error("NFDRS checkpoint write failed");
    }

    void load(const std::string& path) {
        FILE* file=std::fopen(path.c_str(),"rb");
        if(!file) throw std::runtime_error("cannot read NFDRS checkpoint");
        char magic[8]; uint64_t size=0;
        bool ok=std::fread(magic,1,8,file)==8 && std::string(magic,8)=="SMFDFM01" && std::fread(&size,sizeof(size),1,file)==1 && size==count;
        for(auto& stick:sticks) if(ok) {DFMCalcState state;ok=state.ReadState(file) && state.m_nodes>1 && state.m_nodes<128 && stick->SetState(state);}
        std::fclose(file);
        if(!ok) throw std::runtime_error("NFDRS checkpoint contract mismatch");
    }
};

PYBIND11_MODULE(_smf_nfdrs,module) {
    module.attr("upstream_commit")="84223b95fd395a62ea344257f80a9949cee71e6e";
    py::class_<FuelGrid>(module,"FuelGrid")
        .def(py::init<Array>()).def("update",&FuelGrid::update,py::arg("temperature"),py::arg("humidity"),py::arg("radiation"),py::arg("rain"),py::arg("elapsed")=1.)
        .def("moisture",&FuelGrid::moisture).def("anchor10",&FuelGrid::anchor10).def("save",&FuelGrid::save).def("load",&FuelGrid::load);
}
