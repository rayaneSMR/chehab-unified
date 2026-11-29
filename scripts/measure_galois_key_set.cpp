#include <seal/seal.h>
#include <iostream>
#include <sstream>
using namespace seal;
size_t ser(const Serializable<GaloisKeys>& k){ std::stringstream ss; return k.save(ss); }
size_t ser2(const GaloisKeys& k, compr_mode_type m){ std::stringstream ss; return k.save(ss,m); }
int main(){
  EncryptionParameters p(scheme_type::bfv);
  size_t n=16384; p.set_poly_modulus_degree(n);
  p.set_coeff_modulus(CoeffModulus::BFVDefault(n));
  p.set_plain_modulus(PlainModulus::Batching(n,20));
  SEALContext ctx(p);
  KeyGenerator kg(ctx);
  GaloisKeys all; kg.create_galois_keys(all);
  GaloisKeys one; kg.create_galois_keys(std::vector<int>{1}, one);
  GaloisKeys two; kg.create_galois_keys(std::vector<int>{1,2}, two);
  std::cout<<"save_size all "<<all.save_size()<<" one "<<one.save_size()<<" two "<<two.save_size()<<"\n";
  for(auto m:{compr_mode_type::none,compr_mode_type::zlib,compr_mode_type::zstd}){
    std::cout<<"mode "<<int(m)<<" all "<<ser2(all,m)<<" one "<<ser2(one,m)<<" two "<<ser2(two,m)<<"\n"; }
}
